# Data, software and notices

## Included material

- **MNIST.** The sample picker and short training lesson contain subsets
  of the MNIST database by Yann LeCun, Corinna Cortes and Christopher J. C.
  Burges, derived from NIST Special Databases 1 and 3. See the [dataset
  description](https://yann.lecun.com/exdb/mnist/) and [NIST provenance](https://www.nist.gov/itl/products-and-services/emnist-dataset).
  `tools/stage.py` downloads the full IDX files from the Google-hosted
  `cvdf-datasets/mnist` mirror or the `ossci-datasets` mirror when requested.
  `tools/digits.py` pins their SHA-256 hashes. Original example indices are
  stored in the two fixtures. The official training and test archives are
  excluded from the release.
- **Books.** The pre-1950 collections used for training contain works
  identified by Project Gutenberg IDs. The filters use the supplied metadata.
  The release includes derived parameters, a tokenizer, split metadata,
  aggregate measurements, hand-written prompts and model-generated examples.
  Raw books and encoded book streams are excluded. Public-domain status can
  differ by country. Review rights before redistributing data or samples.
- **Typography.** Local WOFF2 files for Inter, JetBrains Mono and Space
  Grotesk are provided under the SIL Open Font License 1.1. Original notices
  and license text: [Inter](web/fonts/inter-OFL.txt),
  [JetBrains Mono](web/fonts/jetbrains-mono-OFL.txt) and
  [Space Grotesk](web/fonts/space-grotesk-OFL.txt).
- **libaom.** `tools/force_wiener.patch` changes the encoder’s selection of
  restoration taps when regenerating fixtures. `tools/av1_tile.py` implements
  a fixed-picture syntax using the [AV1 specification](https://aomediacodec.github.io/av1-spec/),
  reference encoder behavior and traced symbol intervals. See `av1/encoder/bitstream.c`,
  `aom_dsp/entenc.c`, `aom_dsp/bitwriter.h` and `aom_dsp/binary_codes_writer.c`
  in the [pinned source](https://aomedia.googlesource.com/aom/+/d772e334cc724105040382a977ebb10dfd393293/).
  [Copyright and license](licenses/libaom.txt) · [Patent terms](licenses/libaom-patents.txt).
- **tinygrad.** The direct HEVC method sequence in `tools/hevc_direct.py`
  follows `nv_encdec` in `tinygrad/runtime/ops_nv.py`. The parser and
  device interface are imported from the
  [pinned checkout](https://github.com/tinygrad/tinygrad/tree/da503a186923e659eaa1e1ecb6da55a34e47888a)
  for the direct test. [MIT notice](licenses/tinygrad.txt).

## Build and runtime dependencies

The [Makefile](Makefile) pins libaom, tinygrad and
[FFmpeg nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers/tree/f2053071ea93137255b6dcf42e9b4c9e0965a44e).
Source checkouts, compiler outputs, downloaded wheels, NVIDIA driver libraries
and Docker images are excluded from the archive. The headers contain their
own license notices. NVIDIA CUDA, NVENC and NVDEC use the driver already
installed on Tower. The host-side direct test extracts `libnvJitLink.so.12`
from a hash-pinned NVIDIA wheel into temporary storage. Its use is subject
to NVIDIA’s license terms.

The public browser demo loads [Pyodide 0.27.7](https://pyodide.org/en/0.27.7/)
and NumPy from jsDelivr. These run in a Web Worker. The local Python demo
does not use a CDN.

The controller uses Python, NumPy and OpenSSH. The GPU container also uses
PyTorch and SentencePiece. Optional browser checks use Playwright Core.
Fixture generation uses FFmpeg, x265 and libaom. Generated test pictures
use synthetic data. The build fetches dependencies into scratch space;
it does not redistribute these executables or install system packages.
