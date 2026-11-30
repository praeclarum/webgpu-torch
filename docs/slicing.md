# Slicing and indexing

JavaScript has no `x[1:, ::2]` syntax, so basic indexing is a method: `x.index(...)` (or `torch.index(x, ...)`). It takes **one entry per dimension, in order**, and every entry is a typed value. Nothing is parsed from strings, so the compiler checks an index expression.

```ts
x.index(0)                        // x[0]
x.index([1, null])                // x[1:]
x.index([], [null, -1])           // x[:, :-1]
x.index("...", [null, null, 2])   // x[..., ::2]
x.index(0, null, [1, 4])          // x[0, None, 1:4]
```

## Index entries

An entry is a `TensorIndex`:

| Entry | Python | Effect on its dimension |
| --- | --- | --- |
| integer `i` | `i` | Selects element `i` and removes the dimension. |
| `Slice` | `start:stop:step` | Keeps a range of the dimension. |
| `null` | `None` | Inserts a new dimension of size 1. It does not consume a dimension of the tensor. |
| `"..."` | `...` | Stands for every dimension that no other entry indexes. At most one per index. |

Dimensions without an entry are kept whole, so `x.index(0)` on a 3-D tensor is `x[0, :, :]`.

## Slices

A `Slice` is a tuple with the parts of Python's `start:stop:step`, in that order. **`null` stands for a part that is left out.**

| Slice | Python | Keeps |
| --- | --- | --- |
| `[]` | `:` | the whole dimension |
| `[1, null]` | `1:` | from element 1 to the end |
| `[null, 3]` | `:3` | the first 3 elements |
| `[1, 4]` | `1:4` | elements 1, 2 and 3 |
| `[-2, null]` | `-2:` | the last 2 elements |
| `[null, -1]` | `:-1` | all but the last element |
| `[null, null, 2]` | `::2` | every 2nd element |
| `[1, null, 2]` | `1::2` | every 2nd element from element 1 |
| `[1, 7, 3]` | `1:7:3` | elements 1 and 4 |

The rules are Python's:

- `start` is inclusive and `stop` is exclusive.
- A missing `start` is the beginning, a missing `stop` is the end, and a missing `step` is 1. `[null, null]` and `[null, null, null]` are the same as `[]`.
- A negative bound counts from the end: `-1` is the last element.
- Bounds are clamped to the dimension rather than rejected, so a slice may be empty: on a dimension of size 3, `[5, 9]` keeps nothing and `[-9, 9]` keeps everything.
- `step` must be a positive integer, as in PyTorch. There are no reversed slices.

A slice has zero, two or three parts. **A one-element `[n]` is an error**, because it has two common readings: Python's `slice(n)` and NumJS take it as `:n`, while reading the tuple by position gives `n:`. Write `[null, n]` or `[n, null]`.

An integer and a slice of length 1 differ in the result's rank, as in Python: `x.index(0)` removes the dimension, `x.index([0, 1])` keeps it with size 1.

## Examples

```ts
const x = torch.tensor([
    [0, 1,  2,  3],
    [4, 5,  6,  7],
    [8, 9, 10, 11],
]);

x.index(1)                         // [4, 5, 6, 7]
x.index(-1, 0)                     // 8
x.index([], 1)                     // [1, 5, 9]
x.index([1, null])                 // [[4, 5, 6, 7], [8, 9, 10, 11]]
x.index([null, -1], [1, 3])        // [[1, 2], [5, 6]]
x.index("...", [null, null, 2])    // [[0, 2], [4, 6], [8, 10]]

x.index(null).shape                // [1, 3, 4]
x.index("...", null).shape         // [3, 4, 1]
x.index(0, null, [1, null]).shape  // [1, 3]
x.index([5, 9]).shape              // [0, 4]
```

## Types

`Slice` and `TensorIndex` are exported from the package root. An index written inline needs no annotation. Annotate one that is stored in a variable, because TypeScript otherwise widens the tuple to an array:

```ts
const rows: torch.Slice = [1, null];
x.index(rows, -1);                 // [7, 11]

const head: torch.TensorIndex[] = [[], [null, 2]];
x.index(...head);                  // [[0, 1], [4, 5], [8, 9]]
```

The names are PyTorch's: `torch::indexing::Slice` and `torch::indexing::TensorIndex` in the C++ API, which also writes the ellipsis as `"..."`.

## The result is a view

`index` never copies. The result shares its tensor's storage and differs only in shape, strides and storage offset, as in PyTorch:

```ts
const v = x.index([1, null], [null, null, 2]);
v.shape;                 // [2, 2]
v.strides;               // [4, 2]
v.storageOffset;         // 4
v.sharesStorageWith(x);  // true
```

So an in-place op on the result writes the tensor it came from. This is how indexed assignment (`x[...] = value` in Python) is written:

```ts
const y = torch.zeros([2, 3]);
y.index([], 1).fill_(7);                              // y[:, 1] = 7
y.index(0, [1, null]).copy_(torch.tensor([1, 2]));    // y[0, 1:] = tensor([1, 2])
// y is [[0, 1, 2], [0, 7, 0]]
```

A key-value cache is filled the same way, one position at a time: `cache.index([], [], pos).copy_(k)` is `cache[:, :, pos] = k`.

`copy_` broadcasts its source to the view's shape. Any other in-place op works the same way, for example `x.index(0).add_(1)`.

Gradients flow through an index: the gradient of the tensor is the result's gradient at the selected elements and zero elsewhere.

## Related view ops

These take a dimension and plain numbers, mirror the PyTorch function of the same name, and also return views:

| Op | Equivalent index on that dimension |
| --- | --- |
| `x.select(dim, i)` | `i` |
| `x.narrow(dim, start, length)` | `[start, start + length]`, but out-of-range arguments are an error |
| `x.slice(dim, start, end, step)` | `[start, end, step]` |
| `x.split(...)`, `x.chunk(...)`, `x.tensorSplit(...)` | consecutive slices |
| `x.unbind(dim)` | each integer in turn |

## Errors

| Index | Error |
| --- | --- |
| `x.index(3)` on a dimension of size 3 | `index 3 is out of bounds for dimension 0 with size 3` |
| `x.index(1.5)` | `index must be an integer, got 1.5` |
| `x.index(0, 0, 0)` on a 2-D tensor | `too many indices for tensor of dimension 2` |
| `x.index("...", 0, "...")` | `an index can only have a single ellipsis ('...')` |
| `x.index([null, null, -1])` | `slice step must be positive` |
| `x.index([1])` | `Invalid slice [1]: expected [], [start, stop] or [start, stop, step] of integers, with null for a part that is left out` |
| `x.index("1:")` | `Invalid index "1:": expected an integer, a slice such as [1, null] or [null, -1, 2], null or "..."` |

## Not supported

- Negative steps.
- Advanced indexing: a tensor or an array of integers, or a boolean mask, as an entry. Use `gather` to pick elements by index.

## For contributors

- `Slice`, `TensorIndex` and the pure functions that resolve them live in `src/shape.ts`: `sliceRange` resolves one slice against a dimension's size like Python's `slice.indices`, and `indexView` turns a whole index into a view's shape, strides and storage offset.
- `index` in `src/ops_artisanal.ts` applies `indexView` through `selection`, which also gives it its gradient. `Tensor.index` forwards to it.
- Use `Slice` and `TensorIndex` wherever an API takes an index expression. Do not parse index strings, and do not introduce a second spelling of a slice.
- A new kind of entry (for example a tensor for advanced indexing) is a new member of `TensorIndex` and a new branch in `indexView` or in `index`.
