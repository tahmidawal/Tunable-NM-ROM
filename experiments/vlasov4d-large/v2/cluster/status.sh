#!/bin/bash
source "$(dirname "$0")/common.sh"
remote "squeue -u \$USER -h -o '%i %j %T %M %l %R %S' | awk '\$2 ~ /^vl_/' ; cd $NS/$A && if ls logs/*.out >/dev/null 2>&1; then tail -n 8 logs/*; fi"
