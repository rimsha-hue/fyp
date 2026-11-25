Per-class F1, option (d). Sources: results/stage_7_model_comparison/per_class_f1.csv, results/stage_8_video/per_class_f1.csv (dev), results/stage_9_test/per_class_f1.csv (test), results/stage_10_fit3d/per_class_f1.csv (set 'all'; Fit3D has only 5 of the 10 classes, empty cells = class not in Fit3D). Test per-class F1 rests on 4-12 clips per class.

| Class | EffGCN A2 dev | EffGCN A2 test | EffGCN A2 Fit3D | EffGCN orig. dev | EffGCN orig. test | EffGCN orig. Fit3D | CTR-GCN dev | CTR-GCN test | CTR-GCN Fit3D | ST-GCN dev | ST-GCN test | ST-GCN Fit3D | V-JEPA 2 dev | V-JEPA 2 test | V-JEPA 2 Fit3D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| barbell_biceps_curl | 0.913 | 0.533 | 1.0 | 0.944 | 0.533 | 0.959 | 0.931 | 0.706 | 1.0 | 0.893 | 0.308 | 1.0 | 0.952 | 1.0 | 0.923 |
| chest_fly_machine | 0.933 | 0.833 |  | 0.939 | 1.0 |  | 0.889 | 0.8 |  | 0.88 | 0.667 |  | 0.979 | 1.0 |  |
| deadlift | 0.963 | 1.0 | 0.986 | 0.943 | 1.0 | 0.814 | 0.889 | 1.0 | 0.986 | 0.868 | 1.0 | 1.0 | 0.926 | 1.0 | 0.971 |
| lateral_raise | 0.904 | 0.909 | 0.986 | 0.932 | 1.0 | 1.0 | 0.944 | 0.833 | 1.0 | 0.93 | 0.769 | 0.906 | 0.943 | 1.0 | 0.933 |
| leg_raises | 0.95 | 1.0 |  | 0.947 | 1.0 |  | 0.974 | 1.0 |  | 0.857 | 0.889 |  | 0.923 | 1.0 |  |
| pull_up | 0.92 | 1.0 |  | 0.885 | 0.923 |  | 0.98 | 1.0 |  | 0.98 | 0.909 |  | 0.92 | 1.0 |  |
| push_up | 0.98 | 1.0 | 0.641 | 0.949 | 0.96 | 0.843 | 0.98 | 1.0 | 0.6 | 0.959 | 0.96 | 0.6 | 0.96 | 1.0 | 0.667 |
| squat | 0.947 | 0.889 | 0.986 | 0.885 | 0.889 | 1.0 | 0.912 | 0.889 | 1.0 | 0.877 | 1.0 | 0.921 | 0.912 | 1.0 | 0.972 |
| tricep_dips | 0.905 | 1.0 |  | 0.9 | 1.0 |  | 0.894 | 0.8 |  | 0.809 | 0.889 |  | 0.927 | 1.0 |  |
| tricep_pushdown | 0.936 | 0.741 |  | 0.913 | 0.769 |  | 0.936 | 0.75 |  | 0.882 | 0.741 |  | 0.968 | 1.0 |  |
