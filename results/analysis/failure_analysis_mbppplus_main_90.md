# Manual failure analysis: main experiment (90 MBPP+ tasks)

Every failed run (317 of 1,080) was read and given one cause; the note for each run is in `manual_notes_mbppplus_main_90.csv`. Causes: task_spec_mismatch = task flagged as problematic (Dataset/mbppplus_main_90_posthoc_flags.csv); wrong_algorithm = fails the visible test; wrong_edge_case = passes the visible test, fails a hidden case; wrong_function_name / wrong_signature = the code does not match the call in the visible test; syntax_error_kept; regression = the first code was correct and a later step broke it; too_slow = correct but times out on large hidden inputs.

| Model | Strategy | Failed | task_spec_mismatch | wrong_algorithm | wrong_edge_case | wrong_function_name | wrong_signature | syntax_error_kept | regression | too_slow |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen | A | 26 | 9 | 12 | 4 | 0 | 0 | 0 | 0 | 1 |
| Qwen | B | 23 | 9 | 6 | 7 | 0 | 0 | 0 | 0 | 1 |
| Qwen | C1 | 22 | 11 | 6 | 5 | 0 | 0 | 0 | 0 | 0 |
| Qwen | C2 | 21 | 9 | 4 | 6 | 1 | 0 | 0 | 0 | 1 |
| DeepSeek | A | 31 | 9 | 11 | 3 | 3 | 3 | 2 | 0 | 0 |
| DeepSeek | B | 30 | 9 | 11 | 3 | 3 | 2 | 2 | 0 | 0 |
| DeepSeek | C1 | 40 | 11 | 10 | 4 | 8 | 3 | 2 | 2 | 0 |
| DeepSeek | C2 | 31 | 9 | 8 | 3 | 3 | 3 | 1 | 4 | 0 |
| Seed-Coder | A | 25 | 10 | 9 | 5 | 0 | 1 | 0 | 0 | 0 |
| Seed-Coder | B | 24 | 10 | 9 | 5 | 0 | 0 | 0 | 0 | 0 |
| Seed-Coder | C1 | 22 | 9 | 8 | 4 | 0 | 1 | 0 | 0 | 0 |
| Seed-Coder | C2 | 22 | 10 | 7 | 5 | 0 | 0 | 0 | 0 | 0 |

## Per task

- **MBPP/6** (2 failed runs: DC1, QC1): Edge cases of the hidden tests: (0, 0) and negative numbers; equal numbers differ at no bit.
- **MBPP/11** (1 failed runs: DC1): Wrong when the character occurs once at each end, e.g. ('a', 'a') should give ''.
- **MBPP/14** (2 failed runs: DA, DB): Wrong volume formula: l*b*h instead of l*b*h/2 (480 instead of 240).
- **MBPP/59** (6 failed runs: DA, DB, DC1, SA, SB, SC2): Wrong octagonal-number formula (correct: n*(3n-2)); Seed-Coder returned a boolean (checked whether n is octagonal).
- **MBPP/63** (2 failed runs: QA, SC1): Qwen A applies abs() to a tuple; Seed-Coder C1 takes the difference across pairs instead of within each pair.
- **MBPP/72** (11 failed runs: DA, DB, DC1, DC2, QA, QB, QC2, SA, SB, SC1, SC2): Wrong number theory: n is a difference of two squares unless n % 4 == 2; models reject odd n or accept n = 2 (mod 4).
- **MBPP/109** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (B): rotations counted from 1 or from 0 are both consistent with the text; models also miscount rotations.
- **MBPP/118** (8 failed runs: DA, DB, DC1, DC2, SA, SB, SC1, SC2): Uses split() instead of split(' '); differs on the empty string, where the text's 'split on the space character' gives [''].
- **MBPP/124** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Misreads the arguments (real part and an imaginary number, angle of a + b): one-argument function, complex(a, b) giving pi, or math functions on a complex value.
- **MBPP/130** (1 failed runs: DC1): Returns another item (5) instead of the most frequent one.
- **MBPP/138** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Misreads 'non-zero powers of 2': allows 2^0 = 1 (7 -> True) or tests for a single power of two (10 -> False).
- **MBPP/222** (2 failed runs: DC1, DC2): Unparenthesised generator expression (syntax error) that the agent could not fix.
- **MBPP/235** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Sets the wrong bits (positions 0, 2, ... or all 32 bits); the tests expect positions 1, 3, ... below the highest set bit.
- **MBPP/294** (6 failed runs: DC1, QC1, SA, SB, SC1, SC2): Flagged task (B): the reference keeps only ints; models take the largest number including floats (7.5).
- **MBPP/301** (8 failed runs: DA, DB, DC1, DC2, SA, SB, SC1, SC2): Depth off by one (an empty dict counted as a level) or a syntax error in the model's own example test kept in the code.
- **MBPP/306** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Hard specification (best increasing subsequence of the prefix up to i that ends with element k); every model computes another quantity.
- **MBPP/308** (1 failed runs: QA): Returns the largest products in ascending instead of descending order.
- **MBPP/311** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (B): number with all bits set; models also set the wrong bit (rightmost unset bit or a bit above the number).
- **MBPP/391** (5 failed runs: DA, DB, DC1, DC2, QC1): Flagged task (C): hidden lists of different lengths; index-based solutions raise IndexError. DeepSeek C1 returns one dict instead of a list.
- **MBPP/398** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (C): hidden inputs are nested lists with strings.
- **MBPP/427** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (C): malformed dates in the hidden tests.
- **MBPP/445** (4 failed runs: DA, DB, DC2, SA): Multiplies tuples instead of their elements (TypeError) or returns generators instead of tuples.
- **MBPP/448** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (C): negative n in the hidden tests; many models also get the Perrin sum wrong.
- **MBPP/453** (4 failed runs: DA, DB, DC1, QA): Sums all or odd factors (39) instead of the even factors (26); DeepSeek C1 renamed the function.
- **MBPP/454** (7 failed runs: DC2, QA, QB, QC1, QC2, SA, SB): Regex requires word characters around 'z' and misses inputs such as '*z'; Seed-Coder A fails the visible test.
- **MBPP/473** (8 failed runs: DA, DB, DC1, DC2, SA, SB, SC1, SC2): Returns tuples in arbitrary or original order; the tests expect every tuple sorted. DeepSeek: syntax error or one parameter.
- **MBPP/477** (1 failed runs: DC1): Defines to_lower instead of is_lower.
- **MBPP/591** (1 failed runs: DC1): Defines swap_list instead of swap_List.
- **MBPP/594** (3 failed runs: QA, QB, QC2): Returns odd minus even (or its absolute value) instead of first even minus first odd.
- **MBPP/597** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (C): unsorted arrays and booleans in the hidden tests.
- **MBPP/605** (1 failed runs: DC1): Defines is_prime instead of prime_num.
- **MBPP/610** (3 failed runs: QA, QB, QC2): Removes the element at index k instead of the k-th element (1-based).
- **MBPP/624** (4 failed runs: DA, DB, DC1, DC2): Defines to_upper instead of is_upper.
- **MBPP/633** (6 failed runs: DA, DB, DC1, DC2, QA, QB): Wrong pair counting (ordered pairs or duplicates); DeepSeek defines pair_xor_sum instead of pair_xor_Sum.
- **MBPP/644** (6 failed runs: DC1, QC1, SA, SB, SC1, SC2): Returns the list unchanged when k equals its length, or reverses k + 1 elements; DeepSeek renamed the function.
- **MBPP/721** (4 failed runs: DA, DB, DC1, DC2): Divides by the number of cells instead of the path length 2N - 1.
- **MBPP/731** (1 failed runs: DC1): Computes the total surface area pi*r*(r + l) instead of the lateral area pi*r*l.
- **MBPP/741** (5 failed runs: QA, QB, QC1, QC2, SC1): Empty string: the tests expect True (all characters trivially the same); models return False or crash.
- **MBPP/742** (2 failed runs: DC1, DC2): The agent replaced a correct formula with wrong ones and never returned to it.
- **MBPP/745** (9 failed runs: DA, DB, QA, QB, QC1, QC2, SA, SB, SC2): Divides by the digit 0 (ZeroDivisionError) or keeps numbers containing 0 (e.g. 0 itself).
- **MBPP/752** (9 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SC1): Wrong recurrence (correct: J(n) = J(n-1) + 2 J(n-2)), e.g. 29 instead of 11 for n = 5, although the sequence is given in the text.
- **MBPP/754** (1 failed runs: DC1): Indexes past the end of the shorter lists.
- **MBPP/755** (8 failed runs: DC1, QA, QB, QC1, QC2, SA, SB, SC2): Flagged task (B): None for lists without two distinct values; models also return a duplicate as the second smallest.
- **MBPP/763** (4 failed runs: DA, DB, DC1, DC2): One parameter although the visible test passes the array and its length.
- **MBPP/765** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Wrong polite-number formula or enumeration; Qwen's enumeration is correct but too slow for the large hidden inputs.
- **MBPP/767** (2 failed runs: DA, DC2): Three parameters (array, n, sum) although the visible test passes two.
- **MBPP/771** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (B): the empty expression is expected to be unbalanced.
- **MBPP/788** (4 failed runs: DA, DB, DC1, DC2): Defines create_tuple instead of new_tuple.
- **MBPP/792** (12 failed runs: DA, DB, DC1, DC2, QA, QB, QC1, QC2, SA, SB, SC1, SC2): Flagged task (B): models count nested lists too.
- **MBPP/797** (4 failed runs: DC1, DC2, QA, QB): Wrong range or sum (e.g. sums all numbers); DeepSeek's agent broke a correct first solution.
- **MBPP/809** (5 failed runs: DA, DB, DC2, SA, SB): Compares in the wrong direction (first < second instead of second < first).
