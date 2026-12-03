#!/bin/bash
# k = 16 and k = 4 runs after the k = 8 evaluation has finished (one GPU job at a time)
cd "$(dirname "$0")"
while ps -p $1 > /dev/null; do sleep 5; done
for K in 16 4; do
  JAX_ENABLE_X64=true jaxrun /home/tahmid/Dev/.venv/bin/python train.py $K 20000 > out/train_k$K.log 2>&1
  DEVONLY=1 JAX_ENABLE_X64=true jaxrun /home/tahmid/Dev/.venv/bin/python evaluate.py $K > out/eval_k$K.log 2>&1
done
