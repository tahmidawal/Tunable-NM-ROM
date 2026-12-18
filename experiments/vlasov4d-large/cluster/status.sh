#!/bin/bash
source "$(dirname "$0")/common.sh"
remote "squeue -u \$USER -h -o '%i %j %T %M %l %R %S' | awk '\$2 ~ /^vl_/' ; cd $NS/$A && tail -n 8 logs/*"
