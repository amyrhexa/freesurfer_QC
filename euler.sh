#!/bin/bash

SUBJECTS_DIR="/home/amyr/Public/proc/FreeSurfer"
cd "$SUBJECTS_DIR" || exit 1

OUTPUT_CSV="euler_defects.csv"
echo "subjectID,Left_euler,Right_euler" > "$OUTPUT_CSV"

for sub_dir in */; do
    sub="${sub_dir%/}"

    lh_surf="${sub}/surf/lh.orig.nofix"
    rh_surf="${sub}/surf/rh.orig.nofix"

    if [[ -f "$lh_surf" && -f "$rh_surf" ]]; then
        left_euler=$(mris_euler_number "$lh_surf" 2>/dev/null | rg -o '\d+$')
        right_euler=$(mris_euler_number "$rh_surf" 2>/dev/null | rg -o '\d+$')

        left_euler=${left_euler:-NA}
        right_euler=${right_euler:-NA}

        echo "${sub},${left_euler},${right_euler}" >> "$OUTPUT_CSV"
    fi
done
