"""
HuggingFace model manager — lazy loading with automatic idle unload.
Models: Chronos-T5-Large, Swin-Transformer, BGE-large-en-v1.5, BGE-reranker, BART-large-CNN.
"""
import logging
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_instance = None
_instance_lock = threading.Lock()


def get_instance(config: dict = None) -> "HFModelManager":
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = HFModelManager(config or {})
    return _instance


class HFModelManager:
    """
    Singleton lazy-loader for all HuggingFace models used by weather-disaster-agent.
    Each model is loaded on first use and automatically unloaded after 600s idle.
    """

    IDLE_SECONDS = 600

    def __init__(self, config: dict):
        self.config = config
        self.models_dir = Path(config.get("cache_dir", "./models"))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._device = self._detect_device()
        self._loaded: dict = {}
        self._timers: dict = {}
        self._lock = threading.Lock()
        logger.info("HFModelManager on device: %s", self._device)

    def _detect_device(self) -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _reset_timer(self, key: str):
        if key in self._timers:
            self._timers[key].cancel()
        t = threading.Timer(self.IDLE_SECONDS, self._unload, args=(key,))
        t.daemon = True
        t.start()
        self._timers[key] = t

    def _unload(self, key: str):
        with self._lock:
            if key in self._loaded:
                del self._loaded[key]
                logger.info("Unloaded model: %s (idle timeout)", key)

    # ------------------------------------------------------------------
    # Chronos-T5 — time-series probabilistic forecasting
    # ------------------------------------------------------------------
    def _load_chronos(self):
        key = "chronos"
        if key not in self._loaded:
            try:
                from chronos import ChronosPipeline
                import torch
                model_id = self.config.get("chronos_t5", {}).get("model_id", "amazon/chronos-t5-large")
                pipeline = ChronosPipeline.from_pretrained(
                    model_id,
                    device_map=self._device,
                    torch_dtype=torch.bfloat16 if self._device == "cuda" else torch.float32,
                )
                self._loaded[key] = pipeline
                logger.info("Loaded Chronos-T5: %s", model_id)
            except Exception as exc:
                logger.warning("Chronos-T5 unavailable: %s", exc)
                self._loaded[key] = None
        self._reset_timer(key)
        return self._loaded[key]

    def forecast_timeseries(self, values: list, horizon: int = 3) -> Optional[list]:
        """Run Chronos-T5 probabilistic forecast. Returns median predictions."""
        with self._lock:
            pipeline = self._load_chronos()
        if pipeline is None:
            return None
        try:
            import torch
            context = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
            forecast = pipeline.predict(context, prediction_length=horizon)
            # forecast shape: (num_samples, 1, horizon) — take median across samples
            median = forecast.median(dim=0).values.squeeze(0).tolist()
            return median
        except Exception as exc:
            logger.warning("Chronos forecast failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Swin-Transformer — satellite image classification
    # ------------------------------------------------------------------
    def _load_swin(self):
        key = "swin"
        if key not in self._loaded:
            try:
                from transformers import AutoFeatureExtractor, AutoModelForImageClassification
                import torch
                model_id = self.config.get("swin_transformer", {}).get("model_id", "microsoft/swin-tiny-patch4-window7-224")
                extractor = AutoFeatureExtractor.from_pretrained(model_id)
                model = AutoModelForImageClassification.from_pretrained(model_id).to(self._device)
                model.eval()
                self._loaded[key] = (extractor, model)
                logger.info("Loaded Swin-Transformer: %s", model_id)
            except Exception as exc:
                logger.warning("Swin-Transformer unavailable: %s", exc)
                self._loaded[key] = None
        self._reset_timer(key)
        return self._loaded[key]

    def classify_image(self, image_path: str) -> tuple:
        """Classify a satellite image. Returns (label, confidence_score)."""
        with self._lock:
            loaded = self._load_swin()
        if loaded is None:
            return "unknown", 0.0
        try:
            from PIL import Image
            import torch
            extractor, model = loaded
            img = Image.open(image_path).convert("RGB")
            inputs = extractor(images=img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            probs = outputs.logits.softmax(dim=-1)
            top_idx = probs.argmax().item()
            label = model.config.id2label.get(top_idx, "unknown")
            score = probs[0, top_idx].item()
            return label, score
        except Exception as exc:
            logger.warning("Swin image classification failed: %s", exc)
            return "unknown", 0.0

    # ------------------------------------------------------------------
    # BGE-large — text embeddings
    # ------------------------------------------------------------------
    def _load_bge(self):
        key = "bge_large"
        if key not in self._loaded:
            try:
                from sentence_transformers import SentenceTransformer
                model_id = self.config.get("bge_large", {}).get("model_id", "BAAI/bge-large-en-v1.5")
                model = SentenceTransformer(model_id, device=self._device)
                self._loaded[key] = model
                logger.info("Loaded BGE-large: %s", model_id)
            except Exception as exc:
                logger.warning("BGE-large unavailable: %s", exc)
                self._loaded[key] = None
        self._reset_timer(key)
        return self._loaded[key]

    def encode(self, text: str) -> list:
        with self._lock:
            model = self._load_bge()
        if model is None:
            return self._tfidf_fallback(text)
        try:
            import numpy as np
            vec = model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception as exc:
            logger.warning("BGE encode failed: %s", exc)
            return self._tfidf_fallback(text)

    def encode_batch(self, texts: list) -> list:
        with self._lock:
            model = self._load_bge()
        if model is None:
            return [self._tfidf_fallback(t) for t in texts]
        try:
            vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
            return vecs.tolist()
        except Exception as exc:
            logger.warning("BGE encode_batch failed: %s", exc)
            return [self._tfidf_fallback(t) for t in texts]

    # ------------------------------------------------------------------
    # BGE-reranker
    # ------------------------------------------------------------------
    def _load_reranker(self):
        key = "bge_reranker"
        if key not in self._loaded:
            try:
                from sentence_transformers import CrossEncoder
                model_id = self.config.get("bge_reranker", {}).get("model_id", "BAAI/bge-reranker-large")
                model = CrossEncoder(model_id, device=self._device)
                self._loaded[key] = model
                logger.info("Loaded BGE-reranker: %s", model_id)
            except Exception as exc:
                logger.warning("BGE-reranker unavailable: %s", exc)
                self._loaded[key] = None
        self._reset_timer(key)
        return self._loaded[key]

    def rerank(self, query: str, passages: list, top_k: int = 5) -> list:
        with self._lock:
            model = self._load_reranker()
        if model is None:
            return self._heuristic_rerank(query, passages, top_k)
        try:
            pairs = [(query, p) for p in passages]
            scores = model.predict(pairs)
            ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
            return [p for p, _ in ranked[:top_k]]
        except Exception as exc:
            logger.warning("BGE reranker failed: %s", exc)
            return self._heuristic_rerank(query, passages, top_k)

    # ------------------------------------------------------------------
    # BART-large-CNN — summarization
    # ------------------------------------------------------------------
    def _load_bart(self):
        key = "bart_cnn"
        if key not in self._loaded:
            try:
                from transformers import pipeline
                model_id = self.config.get("bart_cnn", {}).get("model_id", "facebook/bart-large-cnn")
                pipe = pipeline("summarization", model=model_id, device=0 if self._device == "cuda" else -1)
                self._loaded[key] = pipe
                logger.info("Loaded BART-CNN: %s", model_id)
            except Exception as exc:
                logger.warning("BART-CNN unavailable: %s", exc)
                self._loaded[key] = None
        self._reset_timer(key)
        return self._loaded[key]

    def summarize(self, text: str, max_length: int = 150, min_length: int = 40) -> str:
        with self._lock:
            pipe = self._load_bart()
        if pipe is None:
            return self._extractive_summary(text, max_length)
        try:
            result = pipe(text[:4096], max_length=max_length, min_length=min_length, do_sample=False)
            return result[0]["summary_text"]
        except Exception as exc:
            logger.warning("BART summarize failed: %s", exc)
            return self._extractive_summary(text, max_length)

    # ------------------------------------------------------------------
    # Fallbacks
    # ------------------------------------------------------------------
    def _tfidf_fallback(self, text: str, dim: int = 1024) -> list:
        """Deterministic character bigram TF-IDF fallback embedding."""
        import math
        bigrams = [text[i:i+2] for i in range(len(text) - 1)]
        freq: dict = {}
        for bg in bigrams:
            freq[bg] = freq.get(bg, 0) + 1
        vec = [0.0] * dim
        for bg, cnt in freq.items():
            idx = hash(bg) % dim
            vec[idx] += cnt
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def _heuristic_rerank(self, query: str, passages: list, top_k: int) -> list:
        q_words = set(query.lower().split())
        scored = []
        for p in passages:
            p_words = set(p.lower().split())
            score = len(q_words & p_words) / (len(q_words | p_words) + 1e-9)
            scored.append((p, score))
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)
        return [p for p, _ in ranked[:top_k]]

    def _extractive_summary(self, text: str, max_chars: int = 600) -> str:
        sentences = text.replace("\n", " ").split(". ")
        return ". ".join(sentences[:3])[:max_chars]

    def preload(self, models: list = None):
        """Eagerly load specified models. Pass model keys or load all."""
        keys = models or ["bge_large", "bart_cnn"]
        for key in keys:
            if key == "chronos":
                self._load_chronos()
            elif key == "swin":
                self._load_swin()
            elif key == "bge_large":
                self._load_bge()
            elif key == "bge_reranker":
                self._load_reranker()
            elif key == "bart_cnn":
                self._load_bart()
