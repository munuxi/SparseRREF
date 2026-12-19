# Sparse RREF
(exact) Sparse Reduced Row Echelon Form (RREF) in C++

---

*Sparse Gaussian elimination is more an art than a science.*  -- [Spasm](https://github.com/cbouilla/spasm) (Charles Bouillaguet)

----

This header-only library computes the exact RREF of a sparse matrix over a finite field or the rational field, a problem that is common in linear algebra and widely used in number theory, cryptography, theoretical physics, etc. The code is based on the FLINT library, which is a C library for number theory. 

Some algorithms are inspired by [Spasm](https://github.com/cbouilla/spasm), but we do not depend on it. The algorithm here is deterministic (Spasm is random), so once the parameters are given, the result is stable, which is important for some purposes.

### License

[The MIT License (MIT)](https://raw.githubusercontent.com/munuxi/sparse_mat/master/LICENSE)

### Dependence

The code mainly depends on [FLINT](https://flintlib.org/) to support arithmetic, and [BS::thread_pool](https://github.com/bshoshany/thread-pool), [wxf_parser](https://github.com/munuxi/wxf_parser) and [argparse](https://github.com/p-ranav/argparse) (they are included) are also used, for the thread pool, the WXF format and argument parsing.

### What to compute?

The default is mutual search (`--method 0`). For a sparse matrix $M$, this computes its RREF $\Lambda$ up to row and column permutations. The matrix stays in its original row and column order. The pivots, a list of (row, col) pairs, specify the permutations. In pivot order, $\Lambda[\text{rows in pivots},\text{cols in pivots}]$ is the identity matrix after back substitution and upper triangular with `--no-backward-substitution`.

In mutual search, each eligible column chooses the shortest active row containing it. Each row chooses the eligible column with the fewest nonzeros, counting both active rows and earlier pivot rows that will participate in back substitution. Each batch contains only pairs that choose each other. Row ties use the row index. Column ties use the column weight and then the column index. Negative weights exclude a column from pivot selection.

With `--method 1` and the default column weights, the pivot columns are the **leftmost** independent ones. This gives the standard RREF up to row permutation. In the C++ API, custom weights order eligible columns by weight, then column index. Negative weights exclude columns from pivot selection.

Right search (RW) keeps the greedy set of pivot columns $P$ in each batch. Let $\ell(r)$ be the first eligible column of row $r$. Working from right to left in column priority order, RW chooses a row that minimizes

$$
W(c) = \min_{r:\,\ell(r)=c} \left(\mathrm{nnz}(r) + \sum_{j \in (P \cap \mathrm{supp}(r)) \setminus \{c\}} W(j)\right).
$$

Each term in the sum estimates the work triggered by another pivot in the same batch. Ties favor shorter rows, then smaller row indices. Elimination proceeds from left to right within the batch.

The two methods can choose different bases of the column space, so their pivot lists, reduced matrices and kernel bases may differ.

When upgrading from v0.5.0 to v0.5.1, replace `--method 3` with `--method 0` or omit the option for mutual search. Method 1 is unchanged. The former right and left search (0) and hybrid search (2) have been removed.

### How to compile the code

We now only support the rational field $\mathbb Q$ and the field $\mathbb Z/p\mathbb Z$, where $p$ is a prime less than $2^{\texttt{BIT}-1}$ (it's $2^{63}$ on a 64-bit machine), but it is possible to generalize to other fields/rings by some small modification.

It is recommended to use [mimalloc](https://github.com/microsoft/mimalloc) (or other similar library) to dynamically override the standard malloc, especially on Windows.

Example build commands (also add `-lpthread` if pthread is required by the compiler):

Standalone executable:
```bash
g++ main.cpp -o sparserref -O3 -std=c++20 -I$INCLUDE -L$LIB -lflint -lgmp
```

Shared library for [Wolfram LibraryLink](https://reference.wolfram.com/language/guide/LibraryLink.html) API (used by Mathematica package [SparseRREF.wl](SparseRREF.wl), see below):
```bash
g++ sprreflink.cpp -fPIC -shared -O3 -std=c++20 -o sprreflink.dll -I$MATHEMATICA_HOME/SystemFiles/IncludeFiles/C -I$INCLUDE -L$LIB -lflint -lgmp
```
where we assume that the FLINT library and GMP library are installed in `$LIB`, the header files are in `$INCLUDE`,
and `$MATHEMATICA_HOME/SystemFiles/IncludeFiles/C` is the path of Mathematica C header files.

### How to use the code

#### Standalone executable

The file [main.cpp](main.cpp) is an example of how to use the header-only library; its help is

```
Usage: SparseRREF [--help] [--version] [--output VAR]
                  [--kernel] [--method VAR] [--output-pivots]
                  [--field VAR] [--prime VAR] [--threads VAR]
                  [--verbose] [--print_step VAR]
                  [--no-backward-substitution]
                  input_file

(exact) Sparse Reduced Row Echelon Form v0.5.1

Positional arguments:
  input_file                       input file in the Matrix Market exchange formats (MTX),
                                   Sparse/Symbolic Matrix Storage (SMS), or WXF (Wolfram, e.g. from Mathematica)

Optional arguments:
  -h, --help                       shows help message and exits
  -v, --version                    prints version information and exits
  -o, --output                     output file in MTX format, or WXF when the input is WXF [default: "<input_file>.rref"]
  -k, --kernel                     output the kernel (null vectors)
  -m, --method                     method of RREF:
                                   0: mutual search using full column nnz (permuted)
                                   1: right search with recursive row costs (standard RREF up to row permutation) [default: 0]
  -op, --output-pivots             output pivots
  -F, --field                      QQ: rational field
                                   Zp or Fp: Z/p for a prime p [default: "QQ"]
  -p, --prime                      a prime number, only valid when field is Zp [default: "34534567"]
  -t, --threads                    the number of threads  [default: 1]
  -V, --verbose                    prints information of calculation
  -ps, --print_step                print step when --verbose is enabled [default: 100]
  -nb, --no-backward-substitution  no backward substitution
```

With `--verbose`, progress lines are rewritten in place when the output is a terminal and
printed one line per sample (newline-terminated, no carriage returns) when it is redirected
or piped, so `sparserref -V ... > log.txt` yields a clean, parseable log.

The input file format (Matrix Market-like) looks like this:
```
% some comments
number_of_rows number_of_columns number_of_non_zero_values
row_index_1 column_index_1 value_1
row_index_2 column_index_2 value_2
...
row_index_n column_index_n value_n
```
where the row and column indices are 1-based. 

We also support the SMS format. It looks like this:
```
number_of_rows number_of_columns value_type
row_index_1 column_index_1 value_1
row_index_2 column_index_2 value_2
...
row_index_n column_index_n value_n
0 0 0
```
The last line is a dummy line, which is used to indicate the end of the matrix.

The main function is `sparse_mat_rref`; its output is its pivots, and it reduces the input matrix $M$ in place to its RREF $\Lambda$.

#### WXF (Wolfram) input and output

The executable also reads and writes [WXF](https://reference.wolfram.com/language/ref/format/WXF.html), the binary serialization that Wolfram Language's `BinarySerialize` produces, so a matrix can be handed over from Mathematica and taken back without going through a text format:

```bash
sparserref matrix.wxf                # reads matrix.wxf, writes matrix.rref.wxf
sparserref matrix.wxf -o out.wxf     # writes out.wxf
sparserref matrix.wxf -k -op         # matrix.rref.wxf, matrix.wxf.kernel (WXF), matrix.wxf.piv (text)
```

A file is read as WXF exactly when its extension is `.wxf` or `.WXF`; anything else goes through the MTX/SMS reader above. For a WXF run, `--output` is used verbatim, so the file it names holds WXF bytes whatever its name is; the default name is `<input_file>.rref.wxf`, and the side files of `--output-pivots` and `--kernel` are named after the same base (`<input_file>.piv` and `<input_file>.kernel`, or `<output>.piv` and `<output>.kernel` when `--output` is given). The pivots are plain text (`row, col`, 1-based, one pair per line); the RREF and the kernel are WXF.

The expected content is the serialization of the `SparseArray`, that is, `BinarySerialize[mat]`, and the result is written back in the same form, so `BinaryDeserialize` yields a `SparseArray` again. Two practical notes:

* column indices that need 64 bits (roughly, more than $2^{31}$ columns) are refused, since the index type of the build is 32-bit;
* files larger than 1 GiB are memory-mapped instead of being copied into memory.

WXF has its own entry points in the header-only library, `sparse_mat_read_wxf` and `sparse_mat_write_wxf` (with the `sparse_tensor_*` counterparts); `sparse_mat_write` itself does not write WXF, even though `SPARSE_FILE_TYPE_WXF` exists in the `SPARSE_FILE_TYPE` enum.

#### Mathematica API

The Mathematica package [SparseRREF.wl](SparseRREF.wl) calls the functions exported in [sprreflink.cpp](sprreflink.cpp). The default is `"Method" -> "Mutual"` (0). Use `"Method" -> "Right"` (1) for standard RREF up to row permutation.

Example usage:
```mathematica
Needs["SparseRREF`"];
(* or: Needs["SparseRREF`", "/path/to/SparseRREF.wl"]; *)

(* rationals *)
mat = SparseArray @ { {1, 0, 2}, {1/2, 1/3, 1/4} };
rref = SparseRREF[mat];
{rref, kernel, pivots} = SparseRREF[mat, "OutputMode" -> "RREF,Kernel,Pivots", "Method" -> "Right", "BackwardSubstitution" -> True, "Threads" -> $ProcessorCount, "Verbose" -> True, "PrintStep" -> 10];

(* progress lines can be forwarded to the kernel while the computation runs *)
log = OpenWrite["rref.log"];
(* or "LogStream" -> Automatic to print them in this session *)
rref = SparseRREF[mat, "LogStream" -> log, "PrintStep" -> 10];
Close[log];
SparseRREFLog[] (* the log of that call, as a String *)

(* in a notebook, "LogStream" -> "Dynamic" refreshes the progress in a single
   temporary output cell instead of emitting one output cell per line *)
rref = SparseRREF[mat, "LogStream" -> "Dynamic", "PrintStep" -> 10];
SparseRREFLog[] (* every line, not only the last one shown in the cell *)

(* integers mod p *)
mat = SparseArray @ { {10, 0, 20}, {30, 40, 50} };
p = 7;
{rref, kernel} = SparseRREF[mat, Modulus -> p, "OutputMode" -> "RREF,Kernel", "Method" -> "Mutual", "Threads" -> 0];

(* the standard RREF: with the default weights the right search takes the leftmost columns *)
rref = SparseRREF[mat, Modulus -> p, "Method" -> "Right"];
```

To use this package, you have to compile [sprreflink.cpp](sprreflink.cpp) to a shared library (`sprreflink.dll` on Windows, `sprreflink.so` on Linux, `sprreflink.dylib` on macOS) in the same directory with [SparseRREF.wl](SparseRREF.wl).

The rational entry points exchange the matrix with the kernel as WXF: the package sends `BinarySerialize[mat]` (a `ByteArray`) and reads the answer back with `BinaryDeserialize`, using the same SparseArray layout as the `.wxf` files described above. Since both APIs speak WXF, a matrix can be moved between them, and to and from a file, with `BinarySerialize` / `BinaryDeserialize`.

See comments in [SparseRREF.wl](SparseRREF.wl) for more details.

### Benchmark

SparseRREF v0.5.1 was faster than the published v0.5.0 time on all seven matrices. The largest speedup was **3.60×** on `bs-3`, from 11.55 to 3.21 seconds.

All times are in seconds. SparseRREF reports the time for forward elimination and back substitution, excluding file I/O. The v0.5.1 column gives the median of three runs per matrix. The earlier columns retain the published results, including a single run per matrix for v0.5.0.

| Matrix   | (rows, columns, input nnz, rank)       | Spasm (echelonize + RREF)  |     v0.4.2 |     v0.5.0 |     v0.5.1 |
| -------- | -------------------------------------- | -------------------------: | ---------: | ---------: | ---------: |
| GL7d24   | (21074, 105054, 593892, 18549)         |                 8.5 + 28.0 |       1.67 |       0.58 |   **0.42** |
| M0,6-D10 | (1274688, 616320, 5201280, 493432)     |                 42.8 + 5.4 |      34.39 |      28.61 |  **14.72** |
| bs-1     | (202552, 64350, 11690309, 62130)       |                  2.9 + 0.6 |       0.40 |       0.47 |   **0.32** |
| bs-2     | (709620, 732600, 48819232, 709620)     |                   too slow |      82.24 |      11.78 |   **4.62** |
| bs-3     | (10011551, 2958306, 33896262, 2867955) |                312 + 182.4 |      17.22 |      11.55 |   **3.21** |
| ibp-1    | (69153, 73316, 1117324, 58252)         |              1348 + 3734.4 |       1.90 |       1.02 |   **0.87** |
| ibp-2    | (169323, 161970, 2801475, 135009)      |                   too slow |      10.60 |       4.94 |   **3.17** |

The first two matrices come from [HPAC](https://hpac.imag.fr). The `bs` matrices come from symbolic bootstrap calculations and the `ibp` matrices from integration-by-parts reductions of Feynman integrals. The `M0,6-D10` file contains 5,342,400 entries, including 141,120 explicit zeros, leaving 5,201,280 nonzeros.

#### Test configuration

- The v0.5.1 tests ran on an AMD Ryzen 9 9950X with 32 GiB of RAM and swap on a PCIe 5.0 SSD, using Arch Linux x86-64 under WSL 2, GCC 16.2.1 (`-O3 -std=c++20`) and FLINT 3.6.0.
- SparseRREF used `-V -t 16 -F Zp -p 1073741827` with each version's default pivot search. Version 0.4.2 used right and left search. Versions 0.5.0 and 0.5.1 used mutual search (methods 3 and 0, respectively).
- [Spasm](https://github.com/cbouilla/spasm) used its default configuration with the same prime. The two numbers give the times for `spasm_echelonize` and `spasm_rref`. Some runs exceeded physical memory and used swap.

### TODO

* Add document.
* Improve the algorithms.
* Add PLUQ decomposition.
* Add more fields/rings.
* Add more functions and parameters to Mathematica API.

### Citing

```bibtex
@software{SparseRREF,
  author    = {Li, Zhenjie},
  title     = {{SparseRREF}: Exact Sparse Reduced Row Echelon Form in {C++}},
  version   = {0.5.0},
  doi       = {10.5281/zenodo.25232534},
  url       = {https://github.com/munuxi/SparseRREF}
}
```
