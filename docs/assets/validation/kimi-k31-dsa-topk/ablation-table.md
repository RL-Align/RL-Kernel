# ablation.json

Data table for the charts `dsa-topk-consistency.png`, `dsa-topk-perf.png`, `dsa-topk-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| lengths | [4096, 8192] |
| runs.4096.ties.queries_with_more_than_topk_visible | 2048 |
| runs.4096.ties.straddling_queries | 1703 |
| runs.4096.ties.straddling_fraction | 0.831543 |
| runs.4096.ties.cutoff_group_size_mean | 2400.13 |
| runs.4096.ties.cutoff_group_size_max | 3069 |
| runs.4096.ties.cutoff_value_zero_fraction | 1 |
| runs.4096.ties.per_query_group | n=4096 min=0 max=3069 mean=997.907 |
| runs.4096.native.queries | 4096 |
| runs.4096.native.queries_differing | 0 |
| runs.4096.native.fraction_queries_differing | 0 |
| runs.4096.native.total_differing_keys | 0 |
| runs.4096.native.per_query_differing_keys | n=4096 min=0 max=0 mean=0 |
| runs.4096.native.first_divergent_query | null |
| runs.4096.native.first_divergent_key | null |
| runs.4096.strict.queries | 4096 |
| runs.4096.strict.queries_differing | 0 |
| runs.4096.strict.fraction_queries_differing | 0 |
| runs.4096.strict.total_differing_keys | 0 |
| runs.4096.strict.per_query_differing_keys | n=4096 min=0 max=0 mean=0 |
| runs.4096.strict.first_divergent_query | null |
| runs.4096.strict.first_divergent_key | null |
| runs.4096.cross.queries | 4096 |
| runs.4096.cross.queries_differing | 1703 |
| runs.4096.cross.fraction_queries_differing | 0.415771 |
| runs.4096.cross.total_differing_keys | 1198307 |
| runs.4096.cross.per_query_differing_keys | n=4096 min=0 max=1469 mean=292.555 |
| runs.4096.cross.first_divergent_query | 2049 |
| runs.4096.cross.first_divergent_key | 1 |
| runs.4096.strict_run_to_run_equal | true |
| runs.4096.zero_score_fraction | 0.744381 |
| runs.4096.attention.native.fraction_queries_differing | 0 |
| runs.4096.attention.native.max_abs | 0 |
| runs.4096.attention.native.mean_abs_per_query | 0 |
| runs.4096.attention.native.per_query_max_abs | n=4096 min=0 max=0 mean=0 |
| runs.4096.attention.cross.fraction_queries_differing | 0.415771 |
| runs.4096.attention.cross.max_abs | 0.18661 |
| runs.4096.attention.cross.mean_abs_per_query | 0.0305011 |
| runs.4096.attention.cross.per_query_max_abs | n=4096 min=0 max=0.18661 mean=0.0305011 |
| runs.4096.attention.strict.fraction_queries_differing | 0 |
| runs.4096.attention.strict.max_abs | 0 |
| runs.4096.attention.strict.mean_abs_per_query | 0 |
| runs.4096.attention.strict.per_query_max_abs | n=4096 min=0 max=0 mean=0 |
| runs.8192.ties.queries_with_more_than_topk_visible | 6144 |
| runs.8192.ties.straddling_queries | 5839 |
| runs.8192.ties.straddling_fraction | 0.950358 |
| runs.8192.ties.cutoff_group_size_mean | 3969.47 |
| runs.8192.ties.cutoff_group_size_max | 6196 |
| runs.8192.ties.cutoff_value_zero_fraction | 1 |
| runs.8192.ties.per_query_group | n=8192 min=0 max=6196 mean=2829.31 |
| runs.8192.native.queries | 8192 |
| runs.8192.native.queries_differing | 0 |
| runs.8192.native.fraction_queries_differing | 0 |
| runs.8192.native.total_differing_keys | 0 |
| runs.8192.native.per_query_differing_keys | n=8192 min=0 max=0 mean=0 |
| runs.8192.native.first_divergent_query | null |
| runs.8192.native.first_divergent_key | null |
| runs.8192.strict.queries | 8192 |
| runs.8192.strict.queries_differing | 0 |
| runs.8192.strict.fraction_queries_differing | 0 |
| runs.8192.strict.total_differing_keys | 0 |
| runs.8192.strict.per_query_differing_keys | n=8192 min=0 max=0 mean=0 |
| runs.8192.strict.first_divergent_query | null |
| runs.8192.strict.first_divergent_key | null |
| runs.8192.cross.queries | 8192 |
| runs.8192.cross.queries_differing | 5839 |
| runs.8192.cross.fraction_queries_differing | 0.712769 |
| runs.8192.cross.total_differing_keys | 6194923 |
| runs.8192.cross.per_query_differing_keys | n=8192 min=0 max=2048 mean=756.216 |
| runs.8192.cross.first_divergent_query | 2049 |
| runs.8192.cross.first_divergent_key | 0 |
| runs.8192.strict_run_to_run_equal | true |
| runs.8192.zero_score_fraction | 0.754311 |
| runs.8192.attention.native.fraction_queries_differing | 0 |
| runs.8192.attention.native.max_abs | 0 |
| runs.8192.attention.native.mean_abs_per_query | 0 |
| runs.8192.attention.native.per_query_max_abs | n=8192 min=0 max=0 mean=0 |
| runs.8192.attention.cross.fraction_queries_differing | 0.712769 |
| runs.8192.attention.cross.max_abs | 0.384878 |
| runs.8192.attention.cross.mean_abs_per_query | 0.066736 |
| runs.8192.attention.cross.per_query_max_abs | n=8192 min=0 max=0.384878 mean=0.066736 |
| runs.8192.attention.strict.fraction_queries_differing | 0 |
| runs.8192.attention.strict.max_abs | 0 |
| runs.8192.attention.strict.mean_abs_per_query | 0 |
| runs.8192.attention.strict.per_query_max_abs | n=8192 min=0 max=0 mean=0 |
