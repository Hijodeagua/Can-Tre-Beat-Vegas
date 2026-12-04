# Round 2, phase 1: every variant of every family

Cross-validated (CV) numbers chose the champions. Test numbers are shown for information only.
Each variant is scored alone, with raw home and away Elo added, and swapped into the all-in model
in place of the full family. Sorted by the mean of the CV columns.

## Elo (2 features, 5 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **separate and difference** (champion) | 3 | 0.6279 | — | 0.6089 | 0.6184 | 0.6113 | — | 0.5935 |
| full | 2 | 0.6293 | — | 0.6083 | 0.6188 | 0.6100 | — | 0.5928 |
| difference only | 1 | 0.6297 | — | 0.6103 | 0.6200 | 0.6201 | — | 0.5933 |
| home only | 1 | 0.6619 | — | 0.6092 | 0.6356 | 0.6533 | — | 0.5938 |
| away only | 1 | 0.6697 | — | 0.6115 | 0.6406 | 0.6619 | — | 0.5934 |

## Efficiency (32 features, 30 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **ratings and pace** (champion) | 12 | 0.6273 | 0.6208 | 0.6079 | 0.6187 | 0.6061 | 0.5985 | 0.5885 |
| ratings only | 8 | 0.6272 | 0.6251 | 0.6080 | 0.6201 | 0.6048 | 0.5980 | 0.5925 |
| full | 32 | 0.6293 | 0.6212 | 0.6103 | 0.6203 | 0.6089 | 0.6026 | 0.5942 |
| season / both sides / offence and defence | 16 | 0.6338 | 0.6222 | 0.6053 | 0.6204 | 0.6145 | 0.6043 | 0.5892 |
| last 10 / both sides / offence and defence | 16 | 0.6437 | 0.6218 | 0.6094 | 0.6250 | 0.6248 | 0.6066 | 0.5925 |
| four factors only | 20 | 0.6435 | 0.6249 | 0.6095 | 0.6260 | 0.6342 | 0.6115 | 0.5933 |
| both windows / both sides / defence | 12 | 0.6538 | 0.6269 | 0.6057 | 0.6288 | 0.6356 | 0.6046 | 0.5929 |
| both windows / both sides / offence | 20 | 0.6495 | 0.6266 | 0.6109 | 0.6290 | 0.6392 | 0.6072 | 0.5920 |
| both windows / home / offence and defence | 16 | 0.6592 | 0.6223 | 0.6076 | 0.6297 | 0.6518 | 0.6071 | 0.5904 |
| last 10 / both sides / offence | 10 | 0.6579 | 0.6255 | 0.6069 | 0.6301 | 0.6511 | 0.6092 | 0.5923 |
| season / both sides / offence | 10 | 0.6527 | 0.6309 | 0.6085 | 0.6307 | 0.6452 | 0.6096 | 0.5910 |
| season / both sides / defence | 6 | 0.6572 | 0.6272 | 0.6089 | 0.6311 | 0.6392 | 0.6046 | 0.5915 |
| season / home / offence and defence | 8 | 0.6601 | 0.6266 | 0.6088 | 0.6318 | 0.6538 | 0.6099 | 0.5914 |
| last 10 / away / offence and defence | 8 | 0.6711 | 0.6248 | 0.6091 | 0.6350 | 0.6624 | 0.6089 | 0.5943 |
| last 10 / home / offence and defence | 8 | 0.6707 | 0.6260 | 0.6091 | 0.6353 | 0.6579 | 0.6079 | 0.5934 |
| both windows / home / defence | 6 | 0.6728 | 0.6273 | 0.6069 | 0.6357 | 0.6631 | 0.6101 | 0.5910 |
| both windows / away / offence and defence | 16 | 0.6705 | 0.6284 | 0.6104 | 0.6364 | 0.6562 | 0.6080 | 0.5928 |
| both windows / home / offence | 10 | 0.6758 | 0.6267 | 0.6077 | 0.6367 | 0.6714 | 0.6097 | 0.5916 |
| season / home / defence | 3 | 0.6770 | 0.6287 | 0.6058 | 0.6371 | 0.6664 | 0.6105 | 0.5930 |
| last 10 / away / offence | 5 | 0.6755 | 0.6275 | 0.6085 | 0.6372 | 0.6758 | 0.6115 | 0.5919 |
| last 10 / both sides / defence | 6 | 0.6783 | 0.6260 | 0.6076 | 0.6373 | 0.6528 | 0.6023 | 0.5934 |
| last 10 / home / offence | 5 | 0.6803 | 0.6261 | 0.6056 | 0.6373 | 0.6733 | 0.6080 | 0.5915 |
| season / away / offence and defence | 8 | 0.6725 | 0.6313 | 0.6090 | 0.6376 | 0.6576 | 0.6055 | 0.5949 |
| season / home / offence | 5 | 0.6778 | 0.6289 | 0.6087 | 0.6385 | 0.6729 | 0.6102 | 0.5905 |
| both windows / away / offence | 10 | 0.6766 | 0.6326 | 0.6098 | 0.6397 | 0.6698 | 0.6085 | 0.5902 |
| last 10 / home / defence | 3 | 0.6859 | 0.6279 | 0.6070 | 0.6403 | 0.6724 | 0.6084 | 0.5920 |
| both windows / away / defence | 6 | 0.6842 | 0.6307 | 0.6079 | 0.6410 | 0.6694 | 0.6045 | 0.5943 |
| season / away / offence | 5 | 0.6792 | 0.6368 | 0.6088 | 0.6416 | 0.6675 | 0.6087 | 0.5903 |
| season / away / defence | 3 | 0.6864 | 0.6322 | 0.6063 | 0.6417 | 0.6739 | 0.6063 | 0.5931 |
| last 10 / away / defence | 3 | 0.6899 | 0.6305 | 0.6063 | 0.6422 | 0.6796 | 0.6062 | 0.5929 |

## Shot profile (52 features, 30 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **last 10 / both sides / offence and defence** (champion) | 26 | 0.6656 | 0.6263 | 0.6073 | 0.6331 | 0.6529 | 0.6060 | 0.5928 |
| rates only | 24 | 0.6680 | 0.6313 | 0.6064 | 0.6352 | 0.6519 | 0.6063 | 0.5907 |
| rim only | 44 | 0.6662 | 0.6325 | 0.6082 | 0.6356 | 0.6439 | 0.6067 | 0.5917 |
| last 10 / both sides / defence | 12 | 0.6718 | 0.6271 | 0.6080 | 0.6356 | 0.6543 | 0.6081 | 0.5929 |
| both windows / both sides / defence | 24 | 0.6668 | 0.6329 | 0.6074 | 0.6357 | 0.6475 | 0.6101 | 0.5935 |
| season / both sides / defence | 12 | 0.6682 | 0.6323 | 0.6080 | 0.6362 | 0.6495 | 0.6072 | 0.5902 |
| season / both sides / offence and defence | 26 | 0.6681 | 0.6332 | 0.6072 | 0.6362 | 0.6470 | 0.6065 | 0.5899 |
| full | 52 | 0.6651 | 0.6348 | 0.6105 | 0.6368 | 0.6417 | 0.6098 | 0.5917 |
| last 10 / home / offence and defence | 13 | 0.6816 | 0.6260 | 0.6051 | 0.6376 | 0.6734 | 0.6087 | 0.5911 |
| last 10 / home / defence | 6 | 0.6838 | 0.6243 | 0.6080 | 0.6387 | 0.6750 | 0.6083 | 0.5908 |
| season / away / defence | 6 | 0.6800 | 0.6299 | 0.6067 | 0.6389 | 0.6747 | 0.6089 | 0.5885 |
| last 10 / both sides / offence | 14 | 0.6823 | 0.6282 | 0.6075 | 0.6393 | 0.6827 | 0.6114 | 0.5909 |
| last 10 / away / offence and defence | 13 | 0.6820 | 0.6298 | 0.6071 | 0.6396 | 0.6744 | 0.6095 | 0.5906 |
| both windows / home / offence and defence | 26 | 0.6792 | 0.6338 | 0.6072 | 0.6401 | 0.6655 | 0.6096 | 0.5933 |
| both windows / away / offence and defence | 26 | 0.6798 | 0.6336 | 0.6069 | 0.6401 | 0.6681 | 0.6069 | 0.5912 |
| both windows / away / defence | 12 | 0.6814 | 0.6318 | 0.6079 | 0.6404 | 0.6691 | 0.6097 | 0.5879 |
| both windows / home / defence | 12 | 0.6795 | 0.6326 | 0.6093 | 0.6404 | 0.6696 | 0.6111 | 0.5909 |
| season / away / offence and defence | 13 | 0.6810 | 0.6356 | 0.6053 | 0.6406 | 0.6697 | 0.6094 | 0.5914 |
| both windows / both sides / offence | 28 | 0.6823 | 0.6329 | 0.6067 | 0.6406 | 0.6789 | 0.6111 | 0.5926 |
| season / both sides / offence | 14 | 0.6837 | 0.6315 | 0.6069 | 0.6407 | 0.6825 | 0.6102 | 0.5926 |
| season / home / defence | 6 | 0.6798 | 0.6355 | 0.6078 | 0.6410 | 0.6706 | 0.6123 | 0.5900 |
| last 10 / home / offence | 7 | 0.6894 | 0.6297 | 0.6044 | 0.6411 | 0.6833 | 0.6104 | 0.5908 |
| last 10 / away / offence | 7 | 0.6874 | 0.6309 | 0.6059 | 0.6414 | 0.6891 | 0.6130 | 0.5909 |
| last 10 / away / defence | 6 | 0.6851 | 0.6333 | 0.6079 | 0.6421 | 0.6744 | 0.6053 | 0.5914 |
| season / home / offence and defence | 13 | 0.6836 | 0.6356 | 0.6088 | 0.6427 | 0.6678 | 0.6097 | 0.5902 |
| both windows / home / offence | 14 | 0.6904 | 0.6311 | 0.6074 | 0.6430 | 0.6833 | 0.6115 | 0.5911 |
| both windows / away / offence | 14 | 0.6894 | 0.6340 | 0.6076 | 0.6437 | 0.6859 | 0.6096 | 0.5906 |
| season / away / offence | 7 | 0.6918 | 0.6354 | 0.6072 | 0.6448 | 0.6855 | 0.6102 | 0.5900 |
| season / home / offence | 7 | 0.6967 | 0.6325 | 0.6068 | 0.6453 | 0.6872 | 0.6142 | 0.5910 |
| threes only | 8 | 0.7012 | 0.6363 | 0.6074 | 0.6483 | 0.7059 | 0.6117 | 0.5920 |

## Shot quality (16 features, 29 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **full** (champion) | 16 | 0.6496 | 0.6215 | 0.6084 | 0.6265 | 0.6500 | 0.6103 | 0.5918 |
| gap only | 8 | 0.6523 | 0.6227 | 0.6075 | 0.6275 | 0.6543 | 0.6127 | 0.5915 |
| season / both sides / offence and defence | 8 | 0.6540 | 0.6232 | 0.6092 | 0.6288 | 0.6546 | 0.6124 | 0.5929 |
| last 10 / both sides / offence and defence | 8 | 0.6624 | 0.6225 | 0.6063 | 0.6304 | 0.6559 | 0.6086 | 0.5908 |
| both windows / both sides / offence | 8 | 0.6659 | 0.6224 | 0.6083 | 0.6322 | 0.6737 | 0.6133 | 0.5938 |
| both windows / home / offence and defence | 8 | 0.6689 | 0.6233 | 0.6072 | 0.6331 | 0.6717 | 0.6143 | 0.5921 |
| both windows / both sides / defence | 8 | 0.6700 | 0.6238 | 0.6066 | 0.6335 | 0.6607 | 0.6103 | 0.5900 |
| last 10 / both sides / offence | 4 | 0.6747 | 0.6216 | 0.6074 | 0.6346 | 0.6813 | 0.6130 | 0.5903 |
| season / both sides / defence | 4 | 0.6712 | 0.6274 | 0.6063 | 0.6350 | 0.6644 | 0.6106 | 0.5900 |
| season / both sides / offence | 4 | 0.6738 | 0.6247 | 0.6069 | 0.6351 | 0.6753 | 0.6136 | 0.5894 |
| both windows / away / offence | 4 | 0.6764 | 0.6234 | 0.6066 | 0.6355 | 0.6812 | 0.6141 | 0.5913 |
| season / home / offence and defence | 4 | 0.6739 | 0.6268 | 0.6076 | 0.6361 | 0.6793 | 0.6163 | 0.5885 |
| last 10 / home / offence and defence | 4 | 0.6763 | 0.6252 | 0.6069 | 0.6362 | 0.6690 | 0.6100 | 0.5899 |
| both windows / away / offence and defence | 8 | 0.6752 | 0.6255 | 0.6081 | 0.6363 | 0.6765 | 0.6075 | 0.5911 |
| last 10 / both sides / defence | 4 | 0.6806 | 0.6239 | 0.6058 | 0.6367 | 0.6653 | 0.6061 | 0.5891 |
| both windows / home / defence | 4 | 0.6795 | 0.6250 | 0.6065 | 0.6370 | 0.6783 | 0.6115 | 0.5895 |
| season / away / offence and defence | 4 | 0.6783 | 0.6286 | 0.6069 | 0.6379 | 0.6788 | 0.6091 | 0.5905 |
| last 10 / away / offence and defence | 4 | 0.6826 | 0.6252 | 0.6069 | 0.6383 | 0.6764 | 0.6103 | 0.5912 |
| last 10 / away / offence | 2 | 0.6849 | 0.6227 | 0.6090 | 0.6389 | 0.6876 | 0.6116 | 0.5912 |
| both windows / home / offence | 4 | 0.6833 | 0.6262 | 0.6075 | 0.6390 | 0.6887 | 0.6165 | 0.5898 |
| season / away / offence | 2 | 0.6817 | 0.6277 | 0.6077 | 0.6391 | 0.6846 | 0.6080 | 0.5939 |
| last 10 / home / defence | 2 | 0.6859 | 0.6266 | 0.6090 | 0.6405 | 0.6786 | 0.6066 | 0.5914 |
| expected eFG only | 8 | 0.6863 | 0.6292 | 0.6065 | 0.6407 | 0.6807 | 0.6116 | 0.5921 |
| last 10 / home / offence | 2 | 0.6867 | 0.6274 | 0.6088 | 0.6410 | 0.6889 | 0.6102 | 0.5904 |
| season / home / defence | 2 | 0.6889 | 0.6263 | 0.6085 | 0.6412 | 0.6839 | 0.6148 | 0.5916 |
| both windows / away / defence | 4 | 0.6884 | 0.6335 | 0.6065 | 0.6428 | 0.6813 | 0.6096 | 0.5886 |
| season / away / defence | 2 | 0.6881 | 0.6315 | 0.6096 | 0.6431 | 0.6861 | 0.6067 | 0.5902 |
| last 10 / away / defence | 2 | 0.6905 | 0.6304 | 0.6086 | 0.6432 | 0.6832 | 0.6082 | 0.5909 |
| season / home / offence | 2 | 0.6945 | 0.6295 | 0.6081 | 0.6440 | 0.6868 | 0.6133 | 0.5914 |

## Rebounding (8 features, 27 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **last 10 / both sides / defence** (champion) | 2 | 0.6882 | 0.6266 | 0.6074 | 0.6407 | 0.6856 | 0.6078 | 0.5921 |
| last 10 / away / defence | 1 | 0.6912 | 0.6255 | 0.6094 | 0.6420 | 0.6889 | 0.6107 | 0.5911 |
| last 10 / home / offence and defence | 2 | 0.6910 | 0.6278 | 0.6080 | 0.6423 | 0.6867 | 0.6066 | 0.5911 |
| last 10 / away / offence and defence | 2 | 0.6914 | 0.6284 | 0.6071 | 0.6423 | 0.6885 | 0.6096 | 0.5914 |
| last 10 / home / defence | 1 | 0.6904 | 0.6273 | 0.6093 | 0.6424 | 0.6889 | 0.6068 | 0.5912 |
| last 10 / away / offence | 1 | 0.6917 | 0.6263 | 0.6094 | 0.6424 | 0.6889 | 0.6098 | 0.5921 |
| both windows / home / defence | 2 | 0.6907 | 0.6286 | 0.6081 | 0.6425 | 0.6848 | 0.6067 | 0.5911 |
| season / home / offence | 1 | 0.6915 | 0.6264 | 0.6099 | 0.6426 | 0.6890 | 0.6072 | 0.5910 |
| both windows / home / offence and defence | 4 | 0.6895 | 0.6288 | 0.6096 | 0.6426 | 0.6858 | 0.6057 | 0.5902 |
| last 10 / home / offence | 1 | 0.6912 | 0.6272 | 0.6097 | 0.6427 | 0.6892 | 0.6086 | 0.5912 |
| last 10 / both sides / offence | 2 | 0.6908 | 0.6290 | 0.6084 | 0.6427 | 0.6887 | 0.6049 | 0.5910 |
| last 10 / both sides / offence and defence | 4 | 0.6902 | 0.6297 | 0.6084 | 0.6428 | 0.6832 | 0.6070 | 0.5924 |
| both windows / home / offence | 2 | 0.6921 | 0.6277 | 0.6093 | 0.6430 | 0.6883 | 0.6088 | 0.5903 |
| season / home / defence | 1 | 0.6941 | 0.6260 | 0.6092 | 0.6431 | 0.6875 | 0.6099 | 0.5922 |
| full | 8 | 0.6924 | 0.6297 | 0.6079 | 0.6433 | 0.6831 | 0.6087 | 0.5929 |
| both windows / both sides / defence | 4 | 0.6899 | 0.6306 | 0.6098 | 0.6434 | 0.6783 | 0.6033 | 0.5918 |
| season / both sides / offence | 2 | 0.6942 | 0.6280 | 0.6086 | 0.6436 | 0.6929 | 0.6094 | 0.5902 |
| season / home / offence and defence | 2 | 0.6945 | 0.6286 | 0.6080 | 0.6437 | 0.6908 | 0.6092 | 0.5899 |
| season / away / defence | 1 | 0.6922 | 0.6299 | 0.6091 | 0.6437 | 0.6886 | 0.6095 | 0.5922 |
| season / both sides / offence and defence | 4 | 0.6941 | 0.6305 | 0.6072 | 0.6439 | 0.6911 | 0.6091 | 0.5897 |
| season / away / offence | 1 | 0.6974 | 0.6259 | 0.6093 | 0.6442 | 0.6923 | 0.6114 | 0.5917 |
| both windows / away / defence | 2 | 0.6937 | 0.6308 | 0.6083 | 0.6443 | 0.6875 | 0.6092 | 0.5919 |
| both windows / away / offence | 2 | 0.6965 | 0.6305 | 0.6081 | 0.6450 | 0.6904 | 0.6119 | 0.5910 |
| season / both sides / defence | 2 | 0.6947 | 0.6321 | 0.6089 | 0.6452 | 0.6841 | 0.6069 | 0.5913 |
| both windows / both sides / offence | 4 | 0.6959 | 0.6318 | 0.6091 | 0.6456 | 0.6916 | 0.6131 | 0.5913 |
| both windows / away / offence and defence | 4 | 0.6953 | 0.6355 | 0.6088 | 0.6466 | 0.6914 | 0.6138 | 0.5908 |
| season / away / offence and defence | 2 | 0.6979 | 0.6343 | 0.6082 | 0.6468 | 0.6931 | 0.6122 | 0.5911 |

## Schedule and travel (11 features, 6 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **back-to-back flags only** (champion) | 3 | 0.6887 | 0.6250 | 0.6083 | 0.6407 | 0.6901 | 0.6134 | 0.5936 |
| full | 11 | 0.6896 | 0.6244 | 0.6085 | 0.6408 | 0.6892 | 0.6110 | 0.5912 |
| rest only | 7 | 0.6901 | 0.6240 | 0.6086 | 0.6409 | 0.6895 | 0.6098 | 0.5936 |
| travel only | 4 | 0.6916 | 0.6262 | 0.6069 | 0.6415 | 0.6894 | 0.6091 | 0.5937 |
| away only | 6 | 0.6908 | 0.6249 | 0.6105 | 0.6421 | 0.6888 | 0.6095 | 0.5924 |
| home only | 5 | 0.6972 | 0.6239 | 0.6073 | 0.6428 | 0.6888 | 0.6091 | 0.5926 |

## Roster (4 features, 5 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **All-Stars only** (champion) | 2 | 0.6659 | 0.6254 | 0.6061 | 0.6325 | 0.6707 | 0.6116 | 0.5905 |
| full | 4 | 0.6670 | 0.6248 | 0.6091 | 0.6336 | 0.6964 | 0.6140 | 0.5905 |
| home only | 2 | 0.6828 | 0.6253 | 0.6056 | 0.6379 | 0.6937 | 0.6081 | 0.5908 |
| veterans only | 2 | 0.6841 | 0.6294 | 0.6061 | 0.6399 | 0.7045 | 0.6107 | 0.5906 |
| away only | 2 | 0.6842 | 0.6312 | 0.6064 | 0.6406 | 0.6959 | 0.6100 | 0.5907 |

## Availability (4 features, 5 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **full** (champion) | 4 | 0.6460 | 0.6110 | 0.6068 | 0.6213 | 0.6428 | 0.5953 | 0.5928 |
| availability only | 2 | 0.6681 | 0.6155 | 0.6075 | 0.6304 | 0.6732 | 0.5983 | 0.5906 |
| expected All-Stars only | 2 | 0.6655 | 0.6187 | 0.6092 | 0.6311 | 0.6681 | 0.6075 | 0.5929 |
| home only | 2 | 0.6745 | 0.6194 | 0.6066 | 0.6335 | 0.6647 | 0.6006 | 0.5927 |
| away only | 2 | 0.6769 | 0.6205 | 0.6083 | 0.6353 | 0.6789 | 0.6083 | 0.5920 |

## Player value (12 features, 10 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **all four, no gaps** (champion) | 8 | 0.6286 | 0.6162 | 0.6054 | 0.6167 | 0.6263 | 0.6050 | 0.5893 |
| total only | 2 | 0.6296 | 0.6155 | 0.6107 | 0.6186 | 0.6236 | 0.6024 | 0.5904 |
| total and gaps | 6 | 0.6310 | 0.6161 | 0.6088 | 0.6186 | 0.6275 | 0.6034 | 0.5916 |
| full | 12 | 0.6286 | 0.6180 | 0.6094 | 0.6187 | 0.6306 | 0.6061 | 0.5902 |
| top 5 only | 2 | 0.6341 | 0.6143 | 0.6086 | 0.6190 | 0.6424 | 0.6042 | 0.5913 |
| top 3 only | 2 | 0.6390 | 0.6152 | 0.6126 | 0.6223 | 0.6415 | 0.6025 | 0.5914 |
| single best only | 2 | 0.6510 | 0.6192 | 0.6136 | 0.6279 | 0.6433 | 0.6018 | 0.5932 |
| away only | 6 | 0.6619 | 0.6205 | 0.6111 | 0.6312 | 0.6719 | 0.6126 | 0.5959 |
| home only | 6 | 0.6590 | 0.6244 | 0.6152 | 0.6329 | 0.6647 | 0.6121 | 0.5940 |
| gaps only | 4 | 0.6681 | 0.6241 | 0.6131 | 0.6351 | 0.6689 | 0.6039 | 0.5933 |

## Matchup products (16 features, 27 variants)

| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | Test alone | Test with Elo | Test swapped in |
|---|---|---|---|---|---|---|---|---|
| **full** (champion) | 16 | 0.6235 | 0.6148 | 0.6079 | 0.6154 | 0.6047 | 0.5955 | 0.5915 |
| both windows / both offences / ratings | 4 | 0.6243 | 0.6170 | 0.6097 | 0.6170 | 0.6070 | 0.5969 | 0.5946 |
| season / both offences / all products | 8 | 0.6311 | 0.6153 | 0.6085 | 0.6183 | 0.6127 | 0.6001 | 0.5921 |
| season / both offences / ratings | 2 | 0.6325 | 0.6178 | 0.6097 | 0.6200 | 0.6157 | 0.6008 | 0.5899 |
| last 10 / both offences / ratings | 2 | 0.6478 | 0.6257 | 0.6109 | 0.6281 | 0.6296 | 0.6028 | 0.5942 |
| last 10 / both offences / all products | 8 | 0.6501 | 0.6234 | 0.6121 | 0.6285 | 0.6259 | 0.6007 | 0.5936 |
| season / away offence / all products | 4 | 0.6565 | 0.6195 | 0.6097 | 0.6285 | 0.6441 | 0.6023 | 0.5934 |
| both windows / away offence / all products | 8 | 0.6544 | 0.6222 | 0.6098 | 0.6288 | 0.6335 | 0.6061 | 0.5918 |
| both windows / away offence / ratings | 2 | 0.6596 | 0.6256 | 0.6091 | 0.6314 | 0.6439 | 0.6034 | 0.5933 |
| season / away offence / ratings | 1 | 0.6644 | 0.6207 | 0.6110 | 0.6321 | 0.6513 | 0.6048 | 0.5927 |
| both windows / home offence / all products | 8 | 0.6682 | 0.6251 | 0.6096 | 0.6343 | 0.6481 | 0.6049 | 0.5940 |
| both windows / home offence / ratings | 2 | 0.6692 | 0.6258 | 0.6099 | 0.6350 | 0.6546 | 0.6085 | 0.5945 |
| season / home offence / all products | 4 | 0.6733 | 0.6262 | 0.6102 | 0.6366 | 0.6501 | 0.6035 | 0.5988 |
| season / home offence / ratings | 1 | 0.6762 | 0.6241 | 0.6099 | 0.6367 | 0.6646 | 0.6056 | 0.5939 |
| last 10 / away offence / all products | 4 | 0.6708 | 0.6288 | 0.6115 | 0.6370 | 0.6466 | 0.5994 | 0.5947 |
| last 10 / away offence / ratings | 1 | 0.6766 | 0.6292 | 0.6115 | 0.6391 | 0.6661 | 0.6042 | 0.5938 |
| last 10 / home offence / all products | 4 | 0.6824 | 0.6290 | 0.6125 | 0.6413 | 0.6615 | 0.6035 | 0.5973 |
| last 10 / home offence / ratings | 1 | 0.6831 | 0.6302 | 0.6111 | 0.6415 | 0.6709 | 0.6072 | 0.5940 |
| season / both offences / style | 6 | 0.6907 | 0.6263 | 0.6102 | 0.6424 | 0.6825 | 0.6041 | 0.5953 |
| both windows / away offence / style | 6 | 0.6913 | 0.6283 | 0.6092 | 0.6429 | 0.6844 | 0.6081 | 0.5958 |
| season / away offence / style | 3 | 0.6919 | 0.6259 | 0.6125 | 0.6434 | 0.6891 | 0.6077 | 0.5962 |
| last 10 / both offences / style | 6 | 0.6903 | 0.6295 | 0.6115 | 0.6438 | 0.6807 | 0.6041 | 0.5929 |
| both windows / both offences / style | 12 | 0.6920 | 0.6289 | 0.6120 | 0.6443 | 0.6807 | 0.6051 | 0.5965 |
| last 10 / away offence / style | 3 | 0.6906 | 0.6304 | 0.6121 | 0.6444 | 0.6820 | 0.6062 | 0.5949 |
| last 10 / home offence / style | 3 | 0.6913 | 0.6291 | 0.6129 | 0.6444 | 0.6881 | 0.6074 | 0.5963 |
| both windows / home offence / style | 6 | 0.6930 | 0.6305 | 0.6102 | 0.6446 | 0.6857 | 0.6035 | 0.5946 |
| season / home offence / style | 3 | 0.6935 | 0.6311 | 0.6122 | 0.6456 | 0.6873 | 0.6034 | 0.5955 |
