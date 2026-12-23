import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightphishai.data.dataset import CSV_PATH, MinMaxScaler, PhishDataset, resolve_image_path
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.inference.benchmark import benchmark_model
from lightphishai.inference.infer import load_model, predict, predict_batch
from lightphishai.models.encoders import AttentionFusion, TextEncoderTiny
from lightphishai.models.network import ARCH_VERSION, LightPhishAI
from lightphishai.training.train import train


class TestLightPhishAI(unittest.TestCase):
    def test_tokenizer_fit_encode_pad_and_truncate(self):
        tok = CharTokenizer(max_len=10)
        tok.fit(["https://a.io"])
        ids = tok.encode("https://a.io/extra")
        self.assertEqual(len(ids), 10)
        short = tok.encode("hi")
        self.assertEqual(len(short), 10)
        self.assertEqual(short[-1], tok.pad_id)

    def test_scaler_round_trip_and_clipping(self):
        data = np.array([[10.0, 0.0, 1.0], [20.0, 1.0, 5.0]], dtype=np.float32)
        scaler = MinMaxScaler().fit(data)
        restored = MinMaxScaler.from_dict(scaler.to_dict())
        np.testing.assert_allclose(scaler.transform(data), restored.transform(data))
        single = restored.transform([15.0, 0.5, 3.0])
        np.testing.assert_allclose(single, [0.5, 0.5, 0.5], atol=1e-6)
        clipped = restored.transform([1000.0, -5.0, 3.0], clip_range=(-1.0, 2.0))
        np.testing.assert_allclose(clipped, [2.0, -1.0, 0.5], atol=1e-6)

    def test_text_encoder_masks_padding_and_pools(self):
        enc = TextEncoderTiny(vocab_size=20, emb_dim=8, hidden=8)
        enc.eval()
        short = torch.tensor([[2, 3, 4, 0, 0, 0]])
        with torch.no_grad():
            out_empty = enc(torch.zeros(1, 8, dtype=torch.long))
            out_short = enc(short)
        self.assertTrue(torch.isfinite(out_empty).all())
        self.assertTrue(torch.isfinite(out_short).all())
        self.assertEqual(out_short.shape, (1, 16))
        self.assertTrue(torch.allclose(out_empty, torch.zeros_like(out_empty)))
        self.assertGreater(float(out_short.abs().sum()), 0.0)

    def test_attention_fusion_modality_dropout(self):
        fusion = AttentionFusion(d_t=16, d_i=16, d_m=8, d_common=16, temperature=1.5, modality_dropout=0.5)
        t = torch.randn(2, 16)
        i = torch.randn(2, 16)
        m = torch.randn(2, 8)
        fusion.train()
        fused_tr, w_tr = fusion(t, i, m)
        self.assertTrue(torch.isfinite(fused_tr).all())
        torch.testing.assert_close(w_tr.sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5)

        fusion.eval()
        with torch.no_grad():
            f1, w1 = fusion(t, i, m)
            f2, w2 = fusion(t, i, m)
        torch.testing.assert_close(f1, f2)
        torch.testing.assert_close(w1, w2)

    def test_model_compact_budget_and_shapes(self):
        model = LightPhishAI(vocab_size=40, meta_in_dim=3)
        model.eval()
        total_params = sum(p.numel() for p in model.parameters())
        # v2 depthwise-separable + SE + Conv1d-BiGRU model is 246,308 params (down 32.7% from v1's 365,764).
        self.assertLess(total_params, 260_000)

        url_ids = torch.randint(0, 40, (2, 96))
        img = torch.rand(2, 3, 224, 224)
        meta = torch.rand(2, 3)
        with torch.no_grad():
            logits, weights = model(url_ids, img, meta)
        self.assertEqual(logits.shape, (2, 1))
        self.assertEqual(weights.shape, (2, 3))
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5)

    def test_dataset_loads_real_images_without_warning(self):
        tok = CharTokenizer(max_len=96)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dset = PhishDataset(CSV_PATH, tokenizer=tok)
            url_ids, img, meta, label, _, img_path = dset[0]
        self.assertEqual(len(dset), 60)
        self.assertEqual(tuple(url_ids.shape), (96,))
        self.assertEqual(tuple(img.shape), (3, 224, 224))
        self.assertEqual(tuple(meta.shape), (3,))
        self.assertEqual(tuple(label.shape), (1,))
        self.assertTrue(os.path.exists(resolve_image_path(img_path)))
        self.assertGreater(float(img.sum()), 0.0, "Expected non-black image tensor.")
        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")

    def test_train_infer_batch_and_benchmark_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = os.path.join(tmp, "test_model_v2.pt")
            train(
                csv_path=CSV_PATH,
                epochs=1,
                batch_size=16,
                lr=1e-3,
                save_path=ckpt_path,
                device="cpu",
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            for key in ("arch_version", "model_config", "model_state", "vocab", "max_len", "meta_in_dim", "meta_cols", "scaler"):
                self.assertIn(key, ckpt)
            self.assertEqual(ckpt["arch_version"], ARCH_VERSION)

            model, tok, device = load_model(ckpt_path, device="cpu")
            self.assertIsNotNone(model.meta_scaler)
            self.assertIsNotNone(model.meta_cols)

            label, prob, weights = predict(
                model,
                tok,
                "https://www.university.org/account/78",
                "data/images/img_0.png",
                [1896.7, 1.0, 48.8],
                device,
            )
            self.assertIn(label, (0, 1))
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
            self.assertAlmostEqual(sum(weights), 1.0, places=5)

            batch_out = predict_batch(
                model,
                tok,
                ["https://www.university.org/account/78", "http://login-update-664.co/auth?id=4141"],
                ["data/images/img_0.png", "data/images/img_1.png"],
                [[1896.7, 1.0, 48.8], [298.7, 0.0, 4.7]],
                device,
            )
            self.assertEqual(len(batch_out), 2)
            self.assertAlmostEqual(batch_out[0][1], prob, places=5)

            stats = benchmark_model(ckpt_path, runs=2, warmup=1, device="cpu")
            self.assertGreater(stats.params, 0)
            self.assertGreater(stats.p50_ms, 0.0)
            self.assertIn("image_enc", stats.module_params)

    def test_numerical_stability_extreme_inputs_and_fp16(self):
        model = LightPhishAI(vocab_size=40, meta_in_dim=3)
        model.eval()
        url_ids = torch.tensor([[2, 3, 4, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.long)
        img = torch.rand(2, 3, 224, 224, dtype=torch.float32)
        extreme_meta = torch.tensor([[1e35, -1e35, 1e20], [1e-35, 0.0, 1e-35]], dtype=torch.float32)
        with torch.no_grad():
            z, w = model(url_ids, img, extreme_meta)
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue(torch.isfinite(w).all())

        model_fp16 = LightPhishAI(vocab_size=40, meta_in_dim=3).to(dtype=torch.float16)
        model_fp16.load_state_dict({k: v.to(dtype=torch.float16) for k, v in model.state_dict().items()})
        model_fp16.eval()
        with torch.no_grad():
            z16, w16 = model_fp16(url_ids, img.to(dtype=torch.float16), torch.zeros(2, 3, dtype=torch.float16))
        self.assertTrue(torch.isfinite(z16).all())
        self.assertTrue(torch.isfinite(w16).all())


if __name__ == "__main__":
    unittest.main()
