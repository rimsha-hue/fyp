# Stage 9 test-access log

- Approved by: Rimsha, 2026-11-22 (chat: go ahead with the plan as written; run if every dev check passes)
- Run id (TestSetGuard): `stage9_final_5arms_20261122_165921`
- Purpose (TestSetGuard): single final test evaluation of the 5 frozen arms (efficientgcn, ctrgcn, stgcn, original, vjepa2), options a and d; approved by Rimsha, 2026-11-22 (chat: go ahead with the plan as written; run if every dev check passes)
- Guard log: `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram_test_access.json`
- Started: 2026-11-22T17:03:05
- Command: `python scripts/eval_test_final.py --run --approved-by "Rimsha, 2026-11-22 (chat: go ahead with the plan as written; run if every dev check passes)" --device cuda:0`
- Git HEAD: `0dc0fd9de053763386e7bb1e714d4fae75a6c1cb`; uncommitted code files: none
- Test hash before opening: 9c5a1976 (full `9c5a19765c88064f18c09750418cc61fcd1184f578f5a5f66b2f24d637330790`)
- pytest: 106 passed, 25 warnings in 8.33s
- Encoder: facebook/vjepa2-vitl-fpc64-256 @ b3c1679b7c34d3255ef3547f27c7b226aefab26f

## Checkpoints verified (SHA-256)

| Checkpoint | SHA-256 |
|---|---|
| efficientgcn_s0 | `4bd0704b722c6a68edb150e9dcac0545a2960794b16e186fba0f88c69762e85b` |
| efficientgcn_s1 | `6aa30435251f38bac7281b4526297d6ebddf9dded533b461c1f0e41132609b88` |
| ctrgcn_s0 | `295a937401261be1b2f5def440a8ad87467c86d7ba2d3061fff585be324ae3b2` |
| ctrgcn_s1 | `a57d79f48e2ad3e5497c0b4d02b56fed4e7227eda5860f82a8d0804d859ae9b6` |
| stgcn_s0 | `4a109063e95ee2add39dba7bb6a556ec2b143d0cad9cefa4a01d4cd03e7e26ce` |
| stgcn_s1 | `a695adedbc52eb52f8d73d8dbd25b15875dd7112b232513462654906310d2be0` |
| original_s0 | `848fb0289e89ff05a3888d05f58e98cd88055f52040774c5a784091c6d2e3f26` |
| original_s1 | `2fb5367418f474bc7d10aafe565ea3ce8bd585bdff2d78350c5f9fcb45806a17` |
| vjepa2_s0 | `cf3cc0dc7f58146762b6824e84309db596ddd1386b78c7fee15f3f12dc22761e` |
| vjepa2_s1 | `89c00f9652c9c06974feb750e0f7b696129b54f5b31ccd852c49bcf5eb0fa615` |

## Dev checks (same process, before opening)

| Check | Result |
|---|---|
| window_cache | PASS |
| original_rel | PASS |
| vjepa2_features | PASS |
| dev_rescore | PASS |

## Test pass

- Test clips evaluated: 68 (all 5 arms, options a and d), one opening
- V-JEPA 2 video problems: none
- Ended: 2026-11-22T17:13:05
- No model, option, checkpoint or setting was changed after the test results were seen.

## Output files (SHA-256)

| File | SHA-256 |
|---|---|
| camera_view_d.csv | `eab65a5aef5c966f735d82745b35a3dafd73a11193cf58917f2e5d3c1849893d` |
| confusion_ctrgcn_a.csv | `72ee529049f21deda28df586be3a2ecd9f3de7b639c9f24bcd071d857af3a47e` |
| confusion_ctrgcn_d.csv | `ab50268f2a6218df4f48e3acb86f47cc71e42d3e7e46b95094e1963ae2c59eaf` |
| confusion_efficientgcn_a.csv | `85fbc9d09ca5f2db13dd12b8d8356269c92da562066a438195b7036ed6204110` |
| confusion_efficientgcn_d.csv | `427b36fb5f3c95dadcf850c4adc2012f6b73b57d82162ce937f6454cfe9ef035` |
| confusion_original_a.csv | `c78a3969f9c351ce9ae31e52e744e2234a2e47902183c29a3496eb93078b339b` |
| confusion_original_d.csv | `8b2a564e905c035e8b80ad40c27909878b16fc4378cf7e8dd266eee3f6c2200f` |
| confusion_stgcn_a.csv | `105a611b6d749f89dfa1c9b3d1428d251c1d623d45d6ebdb39963a30639fd054` |
| confusion_stgcn_d.csv | `d4906ff470a7412da312e795a09d88b45c8710adc3a7ae45477d65126a28e0aa` |
| confusion_vjepa2_a.csv | `030df5abbfbeb4bcf4357519624ad2a0f6bb71be6267eb626b739fa5c2a7548e` |
| confusion_vjepa2_d.csv | `f3f7999ed327a661e99de464f676e636973918df96b9e2a5db3a61aa3762cefb` |
| dev_checks.json | `dd5cb1fb2b8e9eb249e81bab6a6e2f217e03e92df62ccb60581a785c3f4e7942` |
| dev_checks_run.json | `a3989af6a0240d3c7c544581d88e9dbf6b3fee1753c1a52bc9a0154b1b403158` |
| error_overlap_d.csv | `090198aa0f6230c1ae3e3e0a85f2d972cde4c7e52b7c103292b59659056212ba` |
| errors_d.csv | `55b9a83db14d7eef45ebbb457df65b3fddfac674b560ecfef2ca0a1f61bbb0c2` |
| per_class_f1.csv | `35810474d0ca1411ff071b8602c3be18313d48dfe0ab35fef4037905acef9d5d` |
| predictions_clips.csv | `ef5b4262ec149965dd246a253eb9d893f615e1d2a3fb8e15e4cf24f22a79daa7` |
| summary.csv | `1797d8bfaed14765fdcd5c800e8b8eb0a1f53f917b043537dc8a7e0a642aaf9d` |
| summary.json | `65ee27e0b01a61e5b9bd9a8feebdcc4516bca1f2c49572fa867cd7794bdb929f` |
| test_logits_ctrgcn.npz | `87095505e579f1ef18539c27182d5b2c338f4a8957f59b74ea57526df1d3296b` |
| test_logits_efficientgcn.npz | `a87fcb175b5da0c963e41f752601c47219b36e725f7c7c6a7c130f890120e2d3` |
| test_logits_original.npz | `3c448de83b200c420412b401f6ab1923f32d92410fcb8f71f061a1f5da155102` |
| test_logits_stgcn.npz | `ac244c9f2e8bb732b05961675555029731a64bb818328e9145f6ab837ef81c13` |
| test_logits_vjepa2.npz | `013a96e50097a48e00e3920b3ef0bd9c919d4cca5f2a896a89b313e75386a0e5` |
