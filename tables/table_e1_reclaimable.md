| scenario | page_size | allocator | reclaimable % | pages in use | evictions (prefill) | evictions (decode) |
|---|---|---|---|---|---|---|
| s-agent | 16 | append_only | 27.4 | 9928 | 12171712 | 1774640 |
| s-agent | 16 | append_only_decode_evictions_only | 7.9 | 15520 | 0 | 1774640 |
| s-agent | 16 | slot_reuse | 17.5 | 8693 | 12171712 | 1774640 |
| s-agent | 32 | append_only | 32.1 | 5318 | 12171712 | 1774640 |
| s-agent | 32 | slot_reuse | 19.0 | 4442 | 12171712 | 1774640 |
| s-agent | 64 | append_only | 36.1 | 2855 | 12171712 | 1774640 |
| s-agent | 64 | slot_reuse | 20.1 | 2271 | 12171712 | 1774640 |
| s-single | 16 | append_only | 45.3 | 6676 | 12171712 | 256760 |
| s-single | 16 | append_only_decode_evictions_only | 1.1 | 19627 | 0 | 256760 |
| s-single | 16 | slot_reuse | 44.3 | 6566 | 12171712 | 256760 |
| s-single | 32 | append_only | 55.1 | 4137 | 12171712 | 256760 |
| s-single | 32 | slot_reuse | 54.4 | 4084 | 12171712 | 256760 |
| s-single | 64 | append_only | 62.9 | 2570 | 12171712 | 256760 |
| s-single | 64 | slot_reuse | 62.4 | 2545 | 12171712 | 256760 |