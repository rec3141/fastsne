# fastsne

GPU t-SNE for very large TNF tables (nanopore reads, contigs). Single CUDA binary: needs only the CUDA toolkit (cuFFT, cuBLAS, thrust).

Prebuilt Linux x86-64 binaries are attached to each [release](https://github.com/rec3141/fastsne/releases):
`fastsne` (GPU; cuFFT / cuBLAS linked in, so it needs only the NVIDIA driver, 525 or newer, and glibc 2.28+) and
`fastsne_cpu` (fully static; AVX-512 / AVX2 / generic builds, picked at run time).

```
v=v0.3.0; f=fastsne-$v-linux-x86_64.tar.gz
curl -fsSLO https://github.com/rec3141/fastsne/releases/download/$v/$f
curl -fsSL https://github.com/rec3141/fastsne/releases/download/$v/$f.sha256 | sha256sum -c
tar -xzf $f --strip-components=1 -C /usr/local      # bin/, share/fastsne/ (viewer, tools)
```

To build from source (`STATIC=1` gives the self-contained release builds):

```
make gpu                    # fastsne (CUDA): V100, A30/A100, L40S + PTX; CUDA_ARCHS="70 80 89" to change
make cpu                    # fastsne_cpu (OpenMP + FFTW): AVX-512 / AVX2 / generic builds behind a launcher
make install PREFIX=/usr/local      # binaries, plus viewer.html and tools/ under share/fastsne
./fastsne -i tnf.tsv -o tsne.tsv --dedup 2
./fastsne -i @list_of_lrn_files.txt -o tsne.tsv --dedup 2                    # many files
python3 render.py tsne.tsv tsne.png --color labels.tsv --cat                 # quick PNG
```

Input: TSV rows `id<TAB>f1<TAB>f2...` (header lines skipped), or `.fsb` binary files (no parsing): `FSB1`
(float32 values, from `tools/duckdb_export.py`) or `FSB2` (uint16 values, half the size, for whole-number count
tables such as k-mer counts). Both are `magic, int32 D, int64 N, N x D values, ids joined by '\n'`.
`tools/fsb_u16.py IN.fsb OUT.fsb` converts a count table to FSB2 (it refuses anything that is not a whole number
in 0..65535), and `--write-fsb` writes FSB2 whenever that holds. Output: `id x y` in input order.

```
# danaSeq: export TNF + kraken taxon from every dana.duckdb (run in the dana-tools env, which has duckdb + numpy)
WORKERS=4 python tools/duckdb_export.py /data/scratch/tnf_fsb @duckdb_list.txt
ls /data/scratch/tnf_fsb/*.fsb > fsb_files.txt
./fastsne --project ref.model -i @fsb_files.txt -o all.tsv

# colour by genus
python3 tools/kraken_genus.py @kraken_files.txt > genus.tsv     # or the taxon column of the .meta.tsv files
python3 render.py all.tsv all.png --color genus.tsv --cat --ntop 30      # --ntop 0 --no-legend: every genus
```

## Timings (Quadro GV100, 16 threads)

| data | N | total | of which: kNN | optimisation (1000 it) |
|---|---|---|---|---|
| marine assembly tnf.tsv | 1.55M | 14 s | 3 s | 7 s |
| nanopore reads (5.6% of out_dana_bc) | 9.36M | 110 s | 22 s | 45 s |
| nanopore reads (17% of out_dana_bc) | 30.0M | 362 s | 87 s | 152 s |

GPU memory is about 0.9 KB per point (30M peaked at 28 GB of the GV100's 32 GB). Host RAM is about 0.6 KB per point.

Reading 20 GB of text takes about 7 s once it's in the page cache.

## CPU version (`fastsne_cpu.cpp`, OpenMP + FFTW)

Same pipeline, options and model files (a model saved by either build can be projected with either). On Grex:

```
module load arch/avx512 gcc/13.2.0 fftw/3.3.10
make native                 # or `make cpu` for a portable build
./fastsne_cpu -i reads.fsb -o tsne.tsv --dedup 2
```

| Grex node | 1.55M contigs | 9.36M reads (`--dedup 2`) |
|---|---|---|
| genoa, 192 cores (CPU) | 57 s | 103 s, 14.6 GB RAM |
| lgpu, L40S 48 GB | 19 s | 60 s, 8.2 GB GPU |

All 173.5M out_dana_bc reads on one genoa node (192 cores): full embedding in 14 min 47 s (160 GB RAM; layout 533 s,
mostly attraction), or a 27.8M random-sample reference in 4 min 12 s (66 GB; 97 s of it reading all 101 GB to
sample) plus projection of all reads in 5 min 29 s (530k reads/s, 22 GB).

fastsne_cpu sets `OMP_WAIT_POLICY=passive` unless it is already set: spinning OpenMP threads collapse when other
jobs share the CPU (a run that takes 21 s idle took over 120 s spinning with 4 of 16 hardware threads busy, 34 s
passive).

kNN recall@48 on the contigs (1000 queries): 0.89 on both CPU and GPU (32 probes + 1 refinement round, the
default for both). On the CPU, 16 probes give 0.80 and 8 probes without refinement 0.64.

GPU build on Grex: `module load arch/avx2 gcc/13.2.0 cuda/12.4.1; export PATH=$CUDA_HOME/bin:$PATH`, then
`nvcc -O3 -std=c++14 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80
-gencode arch=compute_89,code=sm_89 -o fastsne fastsne.cu -lcufft -lcublas` (V100, A30, L40S in one binary).

## Interactive viewer (WebGL2, tested with 173M points)

```
# one map, one colouring
python3 tools/pack_viewer.py tsne.tsv tsne.fsv --color genus.tsv --title "my reads"      # 6 bytes/point

# several maps and colourings in one file (switch with the Map / Colour by menus)
python3 tools/microscape_contigs.py https://microscape.app/marine-coassembly-flye/ contigs.tsv.gz --cache ms/
python3 tools/pack_viewer.py contigs.fsv --title "co-assembly" \
    --emb "fastsne=contigs_tsne.tsv" --emb "microscape UMAP=contigs.tsv.gz:umap_x,umap_y" \
    --layer "kaiju genus=contigs.tsv.gz:kaiju_genus" --layer "bin=contigs.tsv.gz:bin" \
    --layer "GC=contigs.tsv.gz:gc~num" --layer "depth=contigs.tsv.gz:depth~log"

python3 -m http.server 8765 --bind 127.0.0.1        # then open http://127.0.0.1:8765/viewer.html?data=contigs.fsv
```

Very large sets: `--page-size 25000000` writes `X.json` plus `X.p000.fsv`, `X.p001.fsv`, ... Open
`viewer.html?data=X.json`: pages load one after another and each is drawn as it arrives, so a browser that runs
out of memory still shows the pages it could hold (`&pages=N` caps the number). All 173.5M reads (7 pages, 1.7 GB,
3 colourings) load in about 20 s and draw at about 83 ms per frame on a GV100 in Chrome.

`--layer NAME=FILE:COL` is categorical (empty and `NA` count as unlabelled). `~num` / `~log` bins a numeric column into 64 linear / log steps on a colour ramp.

`viewer.html` is a single file with no dependencies. You can also open it directly and drop a `.fsv` file onto it. It draws every point:
- 30M points take about 47 ms per frame on a GV100, drawn in 4M-point chunks for Firefox's per-draw limit.
- Grey points are drawn first, then coloured points in random order, so each pixel shows roughly its majority category.
- Scroll to zoom, drag to pan.
- Hover shows the category under the cursor.
- Click a point or a list entry to highlight that category (dimmed categories stay clickable); shift-click adds more. Esc or a click on empty space clears the selection.
- Search box: Enter selects all matching categories.
- Sliders for point size, opacity, unlabelled opacity and how far non-selected points are dimmed.
- Save PNG.

## In the browser (`web/`, WebGPU with a JavaScript fallback)

`web/index.html` plus `web/fastsne.js` run the whole pipeline client side: nothing is uploaded and there is no
build step or dependency. Open `index.html` from disk or serve the folder, then drop files on the page.

- Drop one or more feature tables (TSV, `.fsb` FSB1 / FSB2) or reads (FASTQ, FASTA), gzipped or not: they are
  embedded together as one map, drawn while it optimises.
- Reads are counted into canonical k-mers in the browser, one row per read (k = 4: 136 columns, in the column
  order of `tools/shred_tnf.py`; reads under 1000 bp are left out; both are options). Placing reads on a map uses
  the k of the map's table, so reads can go on a map built from a TNF table. `.gz` is inflated by the page
  itself, so files of several gzip members (`cat *.fastq.gz`, bgzip) are read to the end.
- **Watch folder** (Chrome, Edge), or drop a folder: its tables and reads build the map, and files that appear
  later in it or its subfolders are added as they arrive, e.g. a `fastq_pass` folder during a run. A file is taken
  once it has stopped changing, so one that is still being written waits. New files are placed on the map, or the
  map is built again, every time or each time the placed rows outnumber the rows it was built from. With files
  from several subfolders (barcodes) there is a `folder` colouring. Firefox and Safari read a dropped folder once.
- Drop another table once a map exists and the page asks: **place on existing map** (the same placement as
  `--project`: the map stays as it is, each new row goes where its nearest reference rows are) or **rebuild with
  all files**. A drop during a run offers to restart with the new file included.
- Drop a `.model` file written by `--save-model` to place rows on a map made by the native binaries. **Save model**
  writes the same format, so a map made in the browser works with `--project`. **Save TSV** writes `id x y`.
- Drop a label file (`id<TAB>value`, fewer than three numeric columns) to colour the points; numeric values are
  binned on a ramp. Click a legend entry to isolate it, shift-click to add more.
- Options: transform, PCA dims, k, perplexity, iterations, exaggeration, `--dedup`, seed, k-mer length, minimum
  read length, GPU or CPU. 2D maps only.

It is the same algorithm as `fastsne_cpu.cpp` (transform, PCA, cluster-probing kNN with one NN-descent round,
FFT repulsion with the same kernels and grid rules). With WebGPU everything from the kNN scan on runs in compute
shaders: the density splat uses fixed-point atomics, the FFT is a radix 4 / 2 / 3 Stockham transform that skips
the zero-padded rows and columns. Without WebGPU (or with Compute set to CPU) a typed-array port runs in workers;
it gives the same maps but the FFT is slow once the map grows (20k points: 259 s in one thread against 29 s for
`fastsne_cpu` on 3 threads), so it is for small tables. The PCA coordinates are one GPU buffer, so the PCA dims
drop automatically when N x dims does not fit the adapter's buffer limit.

Checks. The JavaScript path against `fastsne_cpu` on a 20k x 136 test table: kNN recall 1.000, repulsive-force
error 1.5 to 2% (the native build's own figure), the same Z / extent trajectory, 10-NN recall of the final map
0.150 against 0.151. The WebGPU path against the JavaScript path on 3k rows: kNN recall 1.000, the same force
error and Z trajectory. Placing 5,000 rows on a native model with WebGPU gives the native coordinates to within
3e-4, and a re-saved model is byte identical. WebGPU has so far only run on Chrome's software adapter, so it is
checked for correctness but there are no timings yet. Read import: the k-mer counts of 6,000 simulated reads
(FASTQ, FASTQ of several gzip members, CRLF, wrapped FASTA; k = 4 and 5) equal counts made with
`shred_tnf.py`'s column map, and the gunzip gives zlib's output for single, concatenated, stored, fixed and
dynamic streams fed in pieces down to 7 bytes. It inflates about 100 MB/s; a `.fastq.gz` is read at about 40 MB/s
of compressed input.
`?iters=500&maxGrid=512` style URL parameters set any option.

## Sample + project (more points than fit in memory)

All of out_dana_bc (903 barcodes with TNF, 173.5M reads; GV100, 62 GB host RAM): `--sample 0.16` keeps each read
with probability 0.16 (a hash of its position, so file and date order do not matter), giving a 27.8M reference in
6 min; projecting all 173.5M reads onto it takes 7 min (8 GB input batches, about 400k reads/s). A projected point goes
to the minimum of its t-SNE attraction to its 16 reference neighbours, not their weighted mean, so points whose
neighbours fall in two clusters land in one of them instead of on a line between them.
In the viewer, pages can be marked `"kind": "reference"` / `"projected"` in `X.json`; projected pages get a
checkbox to hide them.

```
./fastsne -i @all_fsb.txt --sample 0.16 --dedup 2 -o ref.tsv --save-model ref.model
./fastsne --project ref.model -i @all_fsb.txt -o all.tsv
```

```
./fastsne -i @sample.txt -o ref.tsv --dedup 2 --save-model ref.model      # embed a sample, keep the reference
./fastsne --project ref.model -i @all_files.txt -o all.tsv               # stream everything else onto it
```

Projection streams the inputs in batches (`--batch-gb`, 8 GB of text). Each point gets the same transform + PCA as the reference. It is then matched to its 16 nearest reference points through the reference's inverted file, and placed at the minimum of its t-SNE attraction to them (start at the best neighbour, then 20 fixed-point steps). The output adds `nn_dist`, the distance to the nearest reference point, for QC.

On the marine assembly (reference = 50% sample), all 1.55M contigs projected in 3 s. The median GC difference between a contig and its 10 nearest map neighbours was:
- 0.92 for held-out contigs,
- 0.66 for contigs embedded directly,
- 9.6 for random pairs.

The model file is about 136 B per reference point (32-d PCA + 2-d position), i.e. about 4 GB for 30M.

## Spherical maps (`--sphere`)

`--sphere R` embeds on a sphere of radius R instead of a plane (both builds): the same cost with the Cauchy kernel on
chord distance, repulsion from one 3D FFT over the sphere's bounding cube with cubic interpolation, gradients
projected onto the tangent plane. Output is `id lon lat` in degrees. On 905,628 SILVA SSU sequences (5-mer counts,
`--transform sqrt --pca 128`) R 35 with `--h 0.28` keeps the repulsive force error near 1% on the default 512^3
grid and takes about 50 s on a GV100; at h 0.5 the error is about 8%.

```
./fastsne -i refs.fsb -o globe.tsv --transform sqrt --pca 128 --sphere 35 --h 0.28 --save-model globe.model
```

- `--anchor-file F --anchor W1,W2,..` adds a weak spring from each point toward the centroid of its group at each
  rank (F: whitespace-separated group ids, one row per input row, one column per rank, -1 = none). Domain / phylum /
  class / order at 0.001, 0.0005, 0.00025, 0.000125 gathers domains into continents and phyla into countries
  while sequence similarity still sets the detail; ten times stronger pulls each domain into a small cap.
- Spherical models project like planar ones (`--project`, either build); each fixed-point step is put back on the
  sphere.
- `--fixed-y MAP` skips the optimisation and takes positions from an existing map by id (`id x y`, or `id lon lat`
  with `--sphere R`). Saving that as a model places new points by different features with the same map, e.g.
  amplicons (V4, V9, ...) with references cut to the amplicon region: on held-out SILVA sequences a 253 bp V4
  region lands within one unit of its full-length position 77% of the time.
- `--pca` goes up to 128 on the GPU; `--write-knn FILE` writes the kNN graph (N x k int32 row numbers, input order).
- CPU build (`fastsne_cpu`): same options, defaults and model files. On a 50k-row SILVA slice the CPU and GPU
  maps have the same kNN preservation, label agreement, KL and anchor pull (differences at the level of a change
  of seed), and a model saved by either places held-out sequences identically through either build's
  `--project`. The 3D FFT dominates: the default 512^3 grid (R above about 64 at h 0.5, or R 35 with h 0.28)
  needs 3.8 GB of RAM and about 1 s per iteration on 16 threads of an i7-10700K (8 cores, AVX2, shared with
  another job): all 905,628 SILVA sequences (`--sphere auto`, R 79) took 18 min, 17 of them optimisation, against
  under a minute on a GV100. A 50k slice (R 18.7, 162^3 grid) takes about 45 s (37 s optimisation; GPU 12 s).

## 3D maps (`--dims 3`)

`--dims 3` embeds in free 3D (both builds; output `id x y z`). Repulsion uses the sphere's machinery (one 3D FFT,
cubic splat and gather) on a padded grid that is fixed for the run and centred on the points each iteration. Once
the map outgrows the grid, the spacing h grows with the extent in 1.02 steps, and the kernel spectra are recomputed
only when h changes. Defaults: `--h 0.5 --max-grid 1024`. The GPU build shrinks the grid to what fits in free GPU
memory and logs it. Not with `--sphere`, `--anchor-file`, `--fixed-y`, `--save-model` or `--project`.

```
./fastsne_cpu -i refs.fsb -o map3d.tsv --transform sqrt --pca 128 --dims 3 --max-grid 1536
```

**Resolution is the limit.** A 3D map is large and keeps expanding: on GTDB 10 kb fragments the extent is about
240 at 1,250 iterations for 0.2M and 1M points alike, and 540 after 10,250 iterations (0.2M). The bulk of the map
grows, not just outliers. h therefore grows with it, and once h is well above the kernel's width of 1, the grid
cannot resolve the repulsion inside clusters. The measured error of the repulsive force is 3% at h 0.5, 36% at
h 1, and above 90% from h 1.8. The map degrades gradually, not catastrophically. 200k fragments, 1,250 iterations,
10-NN recall of the input kNN:

| | h at the end | recall | genus purity of 10 map neighbours |
|---|---|---|---|
| 2D (h 0.25) | 0.25 | 0.347 | 0.441 |
| 3D, 128^3 grid | 3.2 | 0.286 | 0.404 |
| 3D, 256^3 | 1.8 | 0.333 | 0.439 |
| 3D, 512^3 | 0.96 | 0.363 | 0.453 |
| 3D, 648^3 (GPU) | 0.77 | 0.369 | 0.455 |
| 3D, 512^3, 10,250 iterations | 2.2 | 0.346 | 0.447 |

On 1M fragments (1,250 iterations) 3D at 648^3 gives recall 0.353 and genus purity 0.657, against 0.301 and
0.621 for 2D. So use the largest grid the memory and time allow. The CPU needs 28 bytes per padded cell (30 GB at
1024^3, 101 GB at 1536^3, 240 GB at 2048^3), and the FFT dominates the time: on 12 threads of an i7-10700K, 512^3
takes about 1 s per iteration. The GPU needs 56 bytes per cell; a 648^3 grid fits a 32 GB GV100 alongside 1M
points and takes 0.1 s per iteration.

## Line and circle maps (`--dims 1`, `--circle`; CPU build)

`--dims 1` embeds on a line (output `id x`). Repulsion is one 1D FFT convolution with linear splat and gather;
a 1D grid is cheap, so the defaults are `--h 0.05 --max-grid 4194304` (measured error of the repulsive force about
0.5%). `--circle R|auto` embeds on a circle (output `id angle` in degrees). The kernel acts on chord distance, so it
depends only on the angle between two points and the repulsion is an exact periodic 1D FFT, with no padding. With
`auto` the radius is a free parameter: it starts at 1 and takes gradient steps on the same objective as the points
(with their momentum and gains), so the ring grows the way an unconstrained map does and its ends always meet. A
fixed radius R closes only if the map, which starts in a small arc, grows to 2πR in the iterations given; a line
reaches 370–430 units in the default 2,000 iterations, whatever N. Neither mode combines with `--sphere`,
`--anchor-file`, `--fixed-y`, `--save-model` or `--project`. `--init random` (CPU build, line / plane / 3D / circle)
starts from seeded Gaussian noise instead of the leading PCs. `--trace F [--trace-every N]` writes the line or
circle positions every N iterations (default 10) to F, for animations: int64 N, then per frame an int32 iteration
and N float32 (x, or angle in degrees) in output row order.

```
python3 tools/shred_tnf.py --len 10000 --step 1000 --k 5 genome.fna.gz > shreds.tsv     # or --cov 30 for reads
./fastsne_cpu -i shreds.tsv -o line.tsv --dims 1          # or --circle auto
```

On shreds of finished genomes (`tools/shred_tnf.py`: overlapping windows or simulated reads, canonical 4- or 5-mer
counts) a line map puts overlapping pieces in genome order over stretches of tens of kb (NG50 70–112 kb for 20 kb
windows at 10x and 5-mers) but shuffles the stretches; it does not assemble a genome. A line untangles slowly
(points cannot pass each other), so long lines need many more iterations than the 2D default, and late
exaggeration (`--exag` above 1) tears them apart. The write-up, "Can you assemble a genome with t-SNE?", is at
cryomics.org/reports/tsne-genome-assembly/.

## How it works

1. Row transform (default `sqrt`; `--transform clr` uses pseudocount = half the smallest nonzero frequency of the row), then PCA to 128 dims (clamped to input D).
2. kNN: k-means inverted file (N/1000 clusters, 32 probes), then one NN-descent refinement round. Recall@48 is about 0.87 at 9M.
3. Perplexity affinities on k=48 (perplexity 16).
4. Gradient descent (early exaggeration 12 for 250 iterations, then 1750 more, lr = N/12).
   - Attraction uses a reverse CSR of the kNN graph, so there are no atomics.
   - Repulsion uses one FFT convolution of the gridded density with 1/(1+r²) and analytic gradient kernels (bilinear splat/gather, h=0.25). Measured error of the repulsive force is 2–3%.

## Worms (`--dedup`)

Very high coverage genomes (e.g. *Aquiluna* in a 2.1M-read subset of out_dana_bc) give kNN neighbourhoods made of overlapping reads. The kNN graph is then a 1-D chain along the genome, and t-SNE draws it as worms and rings.

These reads are detectable because they share most of their neighbours with their neighbours: about 0.5 vs a median of 0.2. Global exaggeration does *not* fix the worms (they tangle into a hairball). `--dedup A` gives such reads a lower repulsion mass instead, which acts as local exaggeration, so the group collapses into a compact blob. Groups are touched only where neighbour sharing is above the median by more than `--dedup-margin`. Reasonable values for A are 1–4, with 2 a good default.

Other knobs: `--shrink G` (shrink large label-propagation groups, works for contigs, not for noisy reads), `--mass-file`, `--exag`, `--iters`, `--k`, `--pca`, `--sample F` (subsample rows on read), `--check-knn N`, `--check-grad N`, `--diag FILE`, `--groups FILE`.

## License

GPL-3.0 (see `LICENSE`). The release builds link FFTW (GPL) and NVIDIA's cuFFT / cuBLAS / CUDA runtime, which
NVIDIA permits redistributing in applications.
