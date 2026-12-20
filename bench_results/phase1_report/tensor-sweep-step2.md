# Scholium tensor sweep of cjc-runtime

- CJC revision: `d6cea15061ce88ef1d3051d4888bbc23e5d13c51`
- Seed: `20261117`

| Family | Checks | Pass | Fail |
| --- | --- | --- | --- |
| elementwise and broadcasting | 79 | 79 | 0 |
| views, strides and layout | 37 | 37 | 0 |
| reductions | 58 | 52 | 6 |
| matmul family | 33 | 33 | 0 |
| indexing and sorting | 20 | 20 | 0 |
| neural-network ops | 12 | 12 | 0 |
| edge shapes | 18 | 16 | 2 |
| view consistency | 152 | 113 | 39 |

## Not passing

| Family | Check | Verdict | Summary |
| --- | --- | --- | --- |
| reductions | sum of a slice view | Fail | returned 24015.94335997998, the view's elements sum to 2.686086395220811; it is summing the underlying buffer |
| reductions | mean of a slice view | Fail | returned 2001.328613331665, expected 0.2238405329350676 |
| reductions | sum_axis(1) of a slice view | Fail | failed on valid input: panicked: index out of bounds: the len is 12 but the index is 13 |
| reductions | max_axis(0) of a slice view | Fail | failed on valid input: panicked: index out of bounds: the len is 12 but the index is 13 |
| reductions | sum_axis(1) of a transpose view | Fail | 9200056946495845140 ulps from the reference (limit 2) |
| reductions | max_axis(0) of a transpose view | Fail | values differ from the reference |
| edge shapes | sort_axis of [0,3] | Fail | failed on valid input: panicked: index out of bounds: the len is 0 but the index is 0 |
| edge shapes | argmax of an empty tensor | Fail | returns index 0 for an empty tensor; there is no valid answer (should be an error) |
| view consistency | sum on slice view | Fail | differs from the same op on a contiguous copy |
| view consistency | binned_sum on slice view | Fail | differs from the same op on a contiguous copy |
| view consistency | mean on slice view | Fail | differs from the same op on a contiguous copy |
| view consistency | sum_axis(0) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | sum_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | mean_axis(0) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | mean_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | max_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | min_axis(0) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | var_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | prod_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | sort_axis(1) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | argsort_axis(0) on slice view | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 13 |
| view consistency | sum_axis(0) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | sum_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | mean_axis(0) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | mean_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | max_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | min_axis(0) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | var_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | prod_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | sort_axis(1) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | argsort_axis(0) on transpose view | Fail | differs from the same op on a contiguous copy |
| view consistency | sum on row-slice view (offset, contiguous strides) | Fail | differs from the same op on a contiguous copy |
| view consistency | binned_sum on row-slice view (offset, contiguous strides) | Fail | differs from the same op on a contiguous copy |
| view consistency | mean on row-slice view (offset, contiguous strides) | Fail | differs from the same op on a contiguous copy |
| view consistency | sum_axis(0) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | sum_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | mean_axis(0) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | mean_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | max_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | min_axis(0) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | var_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | prod_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | sort_axis(1) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | argsort_axis(0) on row-slice view (offset, contiguous strides) | Fail | fails on the view but not on a contiguous copy: panicked: index out of bounds: the len is 12 but the index is 12 |
| view consistency | sum on broadcast view (stride 0) | Fail | differs from the same op on a contiguous copy |
| view consistency | binned_sum on broadcast view (stride 0) | Fail | differs from the same op on a contiguous copy |
| view consistency | mean on broadcast view (stride 0) | Fail | differs from the same op on a contiguous copy |
