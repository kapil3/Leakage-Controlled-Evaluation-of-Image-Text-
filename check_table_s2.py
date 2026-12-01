#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Editor point 5: reconcile Supplementary Table S2.

The per-class columns of Table S2 count unique descriptions and description
groups WITHIN each class; the Total row counts them over the whole dataset.
Grouping by exact (normalised, masked) text is done across classes, so a
description that occurs in two classes is counted once in each class row but
only once in the total. This script lists every such description and group.

Usage:
    python check_table_s2.py --meta outputs_v2_template/metadata_v2_masked_grouped.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.meta)

    per = df.groupby('label').agg(images=('text', 'size'), unique_descriptions=('text', 'nunique'),
                                  description_groups=('group', 'nunique'))
    print(per.to_string())
    print('\nSum of class rows :', per.unique_descriptions.sum(), 'unique descriptions,',
          per.description_groups.sum(), 'groups')
    print('Dataset-wide      :', df.text.nunique(), 'unique descriptions,', df.group.nunique(), 'groups')

    multi_t = df.groupby('text').label.nunique()
    multi_t = multi_t[multi_t > 1]
    print(f'\nRaw descriptions that occur in more than one class: {len(multi_t)}')
    for t in multi_t.index:
        sub = df[df.text == t]
        print('  classes:', dict(sub.label.value_counts()), '| sample_ids:', sub.sample_id.tolist())
        print('   text:', t[:200])

    multi_g = df.groupby('group').label.nunique()
    multi_g = multi_g[multi_g > 1]
    print(f'\nDescription groups that span more than one class: {len(multi_g)}')
    for g in multi_g.index:
        sub = df[df.group == g]
        print('  group', g, 'classes:', dict(sub.label.value_counts()), '| sample_ids:', sub.sample_id.tolist())
    print('\nCheck: (sum of rows) - (dataset-wide) should equal the extra class memberships listed above.')
    print('  descriptions:', per.unique_descriptions.sum() - df.text.nunique(), '=',
          int((multi_t - 1).sum()))
    print('  groups      :', per.description_groups.sum() - df.group.nunique(), '=',
          int((multi_g - 1).sum()))


if __name__ == '__main__':
    main()
