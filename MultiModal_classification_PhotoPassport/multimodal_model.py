# multimodal_model.py
import torch
import torch.nn as nn
import timm
import re
# from doctr.io import DocumentFile
# from doctr.models import ocr_predictor

# ---------- MultiModalMobil ----------
class MultiModalModel(nn.Module):
    def __init__(
        self,
        num_classes, # кол-во классов
        img_backbone: str = "efficientnet_b0", # cnn основа - тело
        txt_dim: int = 384, # размер тектового вектора
        img_feat_dim: int = 1280,   # для effnet_b0
        proj_dim: int = 256,  # размерность для выхода
        head_hidden: int = 512, 
        freeze_img_upto: float | None = 0.6,  # доля параметра заморозки
    ):
        super().__init__()

        #backbone: отключаю классификатор
        self.img_backbone = timm.create_model(
            img_backbone, pretrained=True, num_classes=0, global_pool='avg'
        )
        self.img_feat_dim = img_feat_dim

        # Опционально замораживаем параметры
        if freeze_img_upto is not None and 0.0 < freeze_img_upto < 1.0:
            params = list(self.img_backbone.parameters())
            cutoff = int(len(params) * freeze_img_upto)
            for i, p in enumerate(params):
                if i < cutoff:
                    p.requires_grad = False

        # Проекция
        self.img_proj = nn.Linear(self.img_feat_dim, proj_dim)
        self.txt_proj = nn.Linear(txt_dim, proj_dim)

        # Классификатор - голова
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_dim * 2),
            nn.Dropout(0.2),
            nn.Linear(proj_dim * 2, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(head_hidden, num_classes),
        )
        # OCR 
        self.ocr = None
        self._doc_from_images = None
        self._ocr_device = None
        # mean/std used for unnormalization to create PIL images for OCR
        self._img_mean = (0.485, 0.456, 0.406)
        self._img_std = (0.229, 0.224, 0.225)

    def forward(self, images: torch.Tensor, txt_emb: torch.Tensor):

        img_feat = self.img_backbone(images)  

        # Проекции
        img_z = self.img_proj(img_feat)
        txt_z = self.txt_proj(txt_emb)

        # Слияние и классификация
        z = torch.cat([img_z, txt_z], dim=1)
        logits = self.classifier(z)
        return logits
    
    # --------------- OCR helpers (optional) -----------------
    def set_ocr(self, det_arch="db_mobilenet_v3_large", reco_arch="crnn_mobilenet_v3_small",
                pretrained=True, device: torch.device | None = None):

        try:
            from doctr.io import DocumentFile
            from doctr.models import ocr_predictor
        except Exception as e:
            raise ImportError("Для OCR нужен python-doctr.") from e

        # создаём predictor
        self.ocr = ocr_predictor(det_arch=det_arch, reco_arch=reco_arch, pretrained=pretrained)
        if device is not None:
            try:
                self.ocr = self.ocr.to(device)
            except Exception:
                pass
        self._doc_from_images = DocumentFile.from_images
        self._ocr_device = device

    def _tensor_to_pil(self, t: torch.Tensor):
        try:
            from PIL import Image
        except Exception as e:
            raise ImportError("Pillow error or not Pillow") from e

        if t.dim() == 4:
            t = t.squeeze(0)
        t = t.detach().cpu().clone()
        mean = torch.tensor(self._img_mean).view(3, 1, 1)
        std = torch.tensor(self._img_std).view(3, 1, 1)
        t = t * std + mean
        t = (t * 255.0).clamp(0, 255).permute(1, 2, 0).numpy().astype("uint8")
        return Image.fromarray(t)

    def _run_ocr_on_batch(self, images: torch.Tensor, threshold: float = 0.4):
        if self.ocr is None or self._doc_from_images is None:
            raise RuntimeError("OCR не инициализирован.")

        # convert: tensors -> pil image
        pil_imgs = [self._tensor_to_pil(images[i]) for i in range(images.size(0))]
        ocr_result = None

        # попытка передать напрямую 
        try:
            doc = self._doc_from_images(pil_imgs)
            ocr_result = self.ocr(doc)
        except Exception:
            # сохраняем временный файл и передаем пути
            import tempfile, os
            temp_files = []
            try:
                for p in pil_imgs:
                    fd, fname = tempfile.mkstemp(suffix=".jpg")
                    os.close(fd)
                    p.save(fname, "JPEG")
                    temp_files.append(fname)
                doc = self._doc_from_images(temp_files)
                ocr_result = self.ocr(doc)
            finally:
                # удаляем временные файлы
                for f in temp_files:
                    try:
                        os.remove(f)
                    except Exception:
                        pass

        if ocr_result is None:
            raise RuntimeError("OCR failed (neither direct PIL nor temp-file fallback worked).")

        # pфильрация 
        texts = []
        for page in ocr_result.pages:
            page_lines = []
            for block in page.blocks:
                for line in block.lines:
                    line_words = []
                    for word in line.words:
                        conf = getattr(word, "confidence", 1.0)
                        val = getattr(word, "value", "").strip()
                        if conf >= threshold and val:
                            w = val
                            if not (w.startswith("P<") or "<" in w):
                                w = re.sub(r"[^a-zA-Zа-яА-Я0-9\-]", "", w)
                            if w:
                                line_words.append(w)
                    cleaned_line = " ".join(line_words)
                    if cleaned_line:
                        page_lines.append(cleaned_line)
            texts.append("\n".join(page_lines).strip())
        return texts

    def predict_with_ocr(self, images: torch.Tensor, sbert, threshold: float = 0.4, return_texts: bool = False):
        if self.ocr is None:
            raise RuntimeError("OCR не инициализирован.")

        imgs_cpu = images.detach().cpu()
        texts = self._run_ocr_on_batch(imgs_cpu, threshold=threshold)

        # embeddings
        try:
            emb = sbert.encode(texts, convert_to_tensor=True, device="cpu" if self._ocr_device is None else str(self._ocr_device))
        except TypeError:
            emb = sbert.encode(texts, convert_to_tensor=True)
        
        if not torch.is_tensor(emb):
            emb = torch.tensor(emb)

        emb = emb.float()
        target_device = images.device

        if emb.device != target_device:
            emb = emb.to(target_device)
        return texts, emb

