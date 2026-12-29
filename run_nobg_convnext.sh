#!/bin/bash
# 去背資料集 x ConvNeXt-Tiny x {原始, 動態, 輕量} x {water, sun, honey}，依序訓練，不覆蓋 models/
cd "$(dirname "$0")"
TS=$(date +%Y%m%d-%H%M%S)
for m in water sun honey; do
  for v in orig dyn light; do
    case $v in orig) F="";; dyn) F="--dynamic-aug";; light) F="--light-aug";; esac
    python -u train.py --method $m --split splits/${m}_nobg.json --arch convnext_tiny --epochs 40 $F \
      --no-deploy --out-dir runs/$m/${TS}_nobg_convnext_$v > runs_nobg_${m}_convnext_$v.log 2>&1
    echo "done $m $v: $(tail -n 3 runs_nobg_${m}_convnext_$v.log | tr '\n' ' ')" >> runs_nobg_progress.log
  done
done
echo ALL_DONE >> runs_nobg_progress.log
