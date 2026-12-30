# TL1 su macOS arm64 (Apple Silicon) — istruzioni complete

Guida operativa per abilitare, convertire ed eseguire un modello BitNet b1.58 in formato
**TL1** su Apple Silicon (verificato su M1, 4 thread) a partire da un GGUF **I2_S** già
esistente, senza il modello HuggingFace originale.

Riferimenti nel repo:

| cosa | file |
|---|---|
| conversione I2_S → TL1 (lossless) | `utils/convert-i2s-to-tl1.py` |
| generazione kernel + config TL1 | `utils/codegen_tl1.py` |
| header kernel generato | `include/bitnet-lut-kernels.h` |
| tiling config per la conversione | `include/kernel_config.ini` |
| wrapper runtime TL1 (ARM) | `src/ggml-bitnet-lut.cpp` |
| setup automatico | `setup_env.py` |
| build macOS | `docs/macos-arm64.md` |

Tutti i comandi vanno eseguiti dalla radice del repo:

```bash
cd /Users/alessio.palma/W0/DATALAKE/DATABRICKS/bitnet/cpp-bitnet
```

---

## 1. Prerequisiti

- macOS arm64 (Apple Silicon), Xcode Command Line Tools (`clang`, `clang++`), CMake ≥ 3.14.
- Python 3 con `numpy` (per il converter) e `gguf` preso dal submodule:
  `3rdparty/llama.cpp/gguf-py` (lo script lo aggiunge da sé a `sys.path`, ma serve
  che il submodule `3rdparty/llama.cpp` sia presente).
- Modello I2_S di partenza:
  `models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf`
  (ufficiale microsoft/BitNet-b1.58-2B-4T-gguf; 332 tensori: 210 I2_S + 121 F32 + 1 F16).
- Un modello BitNet b1.58: il converter supporta le shape presenti in
  `include/kernel_config.ini`. Per la 2B-4T sono 4 shape `(M, K)` (in ordine ggml, dove
  `ne[0] = K` e `ne[1] = M`):

  | tensore | M (righe/out) | K (colonne/in) |
  |---|---|---|
  | `ffn_down` | 2560 | 6912 |
  | `ffn_gate` / `ffn_up` | 6912 | 2560 |
  | `attn_q` / `attn_o` | 2560 | 2560 |
  | `attn_k` / `attn_v` (GQA, 5 kv head) | 640 | 2560 |

---

## 2. Come funziona (breve)

I2_S e TL1 contengono **gli stessi pesi ternari** `{-1, 0, +1}` a 2 bit/peso più una scala
float32 per tensore; cambia solo il layout dei byte:

- **I2_S canonico** (vedi `dequantize_row_i2_s`/`quantize_i2_s` in
  `3rdparty/llama.cpp/ggml/src/ggml-cpu/quants.c`): blocchi da 32 byte = 128 pesi; dentro
  ogni blocco il byte `gp` contiene gli elementi `gp, 32+gp, 64+gp, 96+gp` ai bit
  6/4/2/0. Codici: `0 = -1`, `1 = 0`, `2 = +1` (il codice 3 non è usato). Dopo `K*M/4`
  byte c'è una coda di 32 byte con la scala `float32` a offset `K*M/4` (i restanti 28
  byte nell'ufficiale sono padding da ignorare).
- **TL1**: stessi valori ma permutati in tile `(BM, BK, bm)` secondo
  `preprocess_weights_tl1()`/`process_tl1()` e `include/kernel_config.ini`. Anche TL1
  occupa `K*M/4` byte + coda di 32 byte con la scala a offset `K*M/4`
  (`ggml_nbytes(TL1) = K*M/4 + 32`; `ggml_bitnet_transform_tensor` legge la scala da
  `qweights + k*m/4`).

Poiché I2_S e TL1 hanno la stessa dimensione in byte per tensore, la conversione è un
**repack lossless in place**: si copia l'i2_s GGUF, si riscrive il payload dei soli 210
tensori I2_S e si cambia il dtype da `I2_S` (36) a `TL1` (38). Il file risultante ha la
stessa dimensione (~1.1 GiB) e conserva embedding F16, norm F32, tokenizer e metadati.

> **Importante:** il layout TL1 dipende da `include/kernel_config.ini` (BM/BK/bm). Header
> compilato `include/bitnet-lut-kernels.h`, `include/kernel_config.ini` e GGUF TL1 devono
> essere generati con gli **stessi** parametri. Se cambi BM/BK/bm devi rigenerare header,
> ricompilare e riconvertire il modello.

---

## 3. Procedura completa (da zero)

### 3.1 Generare i kernel TL1 per la 2B-4T

```bash
python3 utils/codegen_tl1.py --model BitNet-b1.58-2B-4T \
    --BM 320,384,320,160 \
    --BK 128,64,128,64 \
    --bm 64,64,64,32
```

Genera/sovrascrive:

- `include/bitnet-lut-kernels.h`
- `include/kernel_config.ini`

Configurazione usata per la 2B-4T (ordine delle 4 shape: `[2560,6912]`,
`[6912,2560]`, `[2560,2560]`, `[640,2560]`):

| shape (M,K) | BM | BK | bm | by = 256/bm |
|---|---|---|---|---|
| 2560×6912 (`ffn_down`) | 320 | 128 | 64 | 4 |
| 6912×2560 (`ffn_gate`/`up`) | 384 | 64 | 64 | 4 |
| 2560×2560 (`attn_q`/`o`) | 320 | 128 | 64 | 4 |
| 640×2560 (`attn_k`/`v`) | 160 | 64 | 32 | 8 |

Vincoli (verificati da `codegen_tl1.py` e dal packer):
`M % BM == 0`, `K % BK == 0`, `bm ∈ {32, 64}`, `BM % bm == 0`, `BK % by == 0`,
e per il kernel generato `BK % (by*4) == 0` / `BK` multiplo di 8 se `bm=32`, di 4 se `bm=64`.
`n_tile_num = M / BM` viene distribuito tra i thread: conviene `n_tile_num >= n_threads`
(qui 8, 18, 8, 4 tile).

Note sul codegen:

- In `utils/codegen_tl1.py` la voce `"BitNet-b1.58-2B-4T"` è in `ModelShapeDict`.
- Il template non usa più `tensor->backend == GGML_BACKEND_TYPE_CPU` (non esiste in questo
  ggml) e `ggml_bitnet_transform_tensor` fa `return` se la shape non è in tabella.
- Il `#pragma unroll` è stato tolto solo dal loop grande di `lut_ctor`
  (`for k < act_k/16`): con clang su M1 l'unroll completo di 432+ iterazioni faceva
  stallare il compilatore (>15 min). Restano gli unroll sui loop di `tbl_impl` e
  `qgemm_lut` (compilazione ~4 s a `-O3`).

### 3.2 Abilitare e compilare TL1 nel fork

`setup_env.py` per arm64 ora usa `-DBITNET_ARM_TL1=ON` di default
(`COMPILER_EXTRA_ARGS`) e mappa correttamente `BitNet-b1.58-2B-4T`.

Build manuale (equivalente a quanto fatto qui, con le patch llama.cpp già applicate dal
configure):

```bash
cmake -B build -DBITNET_ARM_TL1=ON
cmake --build build -j 8
```

La build esistente in `build/` è già configurata con `BITNET_ARM_TL1:BOOL=ON`; per
verificare:

```bash
grep BITNET_ARM_TL1 build/CMakeCache.txt   # -> BITNET_ARM_TL1:BOOL=ON
```

Il flag abilita `GGML_BITNET_ARM_TL1` in `src/ggml-bitnet-lut.cpp`,
`3rdparty/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c`, `ggml.c`,
`src/llama-model-loader.cpp` e include `include/bitnet-lut-kernels.h`.

Cosa è stato sistemato nel fork per far compilare/funzionare TL1:

- `src/ggml-bitnet-lut.cpp`: la sezione ARM TL1 chiamava `ggml_bitnet_mul_mat_task_init`/
  `_compute` inesistenti. Ora `ggml_bitnet_mul_mat()` implementa direttamente il percorso:
  `ggml_preprocessor` + `ggml_qgemm_lut` per tile, con distribuzione dei tile tra i thread
  e barrier. Gestisce anche `src1->ne[1] > 1` (batch/prefill) iterando sulle colonne.
- `ggml_bitnet_mul_mat_get_wsize()`: dimensione corretta della qlut = `ne10 * 16` byte
  per colonna (prima era `*15`, insufficiente) + scala + padding a 64.
- `ggml_bitnet_can_mul_mat()`: accetta anche batch > 1 (prima solo `ne11 <= 1`; con batch
  > 1 e pesi TL1 si finiva nel path generico senza `vec_dot` → crash), richiede tensori
  2D contigui (`ne[2]=ne[3]=1`, `ne0` coerente).
- `ggml_bitnet_transform_tensor()` (generato): rimossa la condizione `tensor->backend`
  incompatibile; imposta `extra` (puntatore pesi, scala, n_tile_num, BK) al caricamento
  del modello (`llama-model-loader.cpp`).

### 3.3 Convertire I2_S → TL1

Prerequisito: `include/kernel_config.ini` appena generato al punto 3.1.

```bash
PYTHONPATH=3rdparty/llama.cpp/gguf-py python3 utils/convert-i2s-to-tl1.py \
    models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
    models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf
```

(opzionale `--config <path>` per un ini diverso, `--no-verify` per saltare il round-trip;
non serve `PYTHONPATH` perché lo script aggiunge da sé `3rdparty/llama.cpp/gguf-py`.)

Output atteso:

```
kernel config: 4 shapes from include/kernel_config.ini
input: ... (332 tensors, 210 I2_S)
copying ... -> ...
  converted 210/210 tensors (TL1)
output: ... (332 tensors, 210 TL1, 0 I2_S)
OK: lossless I2_S -> TL1 conversion (round-trip verified)
```

Cosa fa in dettaglio:

1. Copia il file i2_s in output.
2. Per ogni tensore `I2_S` con shape GGUF `[K, M]` (→ `M=ne1, K=ne0`, invertite rispetto a
   `shape` del reader: es. `blk.0.ffn_down.weight` ha shape `[6912, 2560]` → M=2560,
   K=6912): decodifica i codici 2-bit in ternario `{-1,0,+1}` (errore se compare il codice
   3), rilegge la scala f32 dalla coda dell'i2_s a offset `K*M/4`, ripacka in TL1 con
   `pad_tl1_shape()` (stessa logica di `preprocess_weights_tl1` del converter HF, con
   `by = 256 // bm`), e scrive `K*M/4` byte TL1 + coda di 32 byte con la scala (28 zeri).
3. Verifica round-trip con `unpack_tl1()` (inverso di `process_tl1`): i ternari
   riottenuti devono essere identici byte-per-byte a quelli decodificati da I2_S.
4. Patchera il dtype del tensore nell'header GGUF (`I2_S=36` → `TL1=38`) e
   `general.file_type` → `42` (`LLAMA_FTYPE_MOSTLY_TL1`), lasciando invariati offset,
   dimensione e tutti gli altri tensori/metadati (tokenizer incluso).
5. Rilegge il file con `gguf.GGUFReader` e controlla `210 TL1, 0 I2_S`.

Note:

- La scala usata è quella **già presente nell'i2_s ufficiale** (range ~0.74–4.60): non
  serve il modello HF né il `weight_scale` dei safetensors (e si evita il bug del branch
  TL1 del converter HF che, sui pesi offline-quantized, calcolerebbe `max(abs(ternary))=1`).
- I 28 byte di padding dopo la scala nell'i2_s ufficiale possono essere non-zero
  (spazzatura): vengono scartati e riscritti a zero.
- Il GGUF TL1 prodotto **non è interscambiabile** con l'i2_s: va usato con il binario
  compilato con header/kernel_config corrispondenti. Non funziona con una build
  `BITNET_ARM_TL1=OFF`.

### 3.4 Eseguire

```bash
./build/bin/llama-completion \
    -m models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf \
    -ngl 0 -t 4 -p "The capital of France is" -n 16 -no-cnv --temp 0
```

- `-ngl 0` evita il backend Metal (non esistono kernel TL1 Metal; in questa build Metal e
  BLAS sono OFF comunque).
- Funziona sia con batch default (`-b 2048 -ub 512`) sia con `-b 1 -ub 1`.
  Con batch > 1 il wrapper costruisce la LUT per ogni colonna/ token in sequenza: il
  prefill è corretto ma non particolarmente veloce; il punto forte è il decode (batch 1).
- `llama-cli`, `llama-server`, `llama-bench`, `llama-completion` usano tutti lo stesso
  percorso CPU.

### 3.5 Verifica di correttezza

Confronto rapido tra i2_s ufficiale e TL1 (stesso prompt, greedy, `--temp 0`):

```bash
for m in i2_s tl1; do
  ./build/bin/llama-completion -m models/BitNet-b1.58-2B-4T/ggml-model-$m.gguf \
      -ngl 0 -t 4 -p "Explain in one sentence why the sky is blue:" \
      -n 40 -no-cnv --temp 0 2>/dev/null > /tmp/out_$m.txt
done
diff /tmp/out_i2_s.txt /tmp/out_tl1.txt && echo IDENTICAL
```

Risultato atteso: `IDENTICAL` (verificato anche su
`"The capital of France is"` → `Paris. Paris is a city ...`).

Per una verifica numerica formale si può usare `utils/i2s_gate/` anche sul modello TL1
(`engine_logits` usa `n_batch = n_ubatch = 2048`; con TL1 il batch > 1 è supportato dal
wrapper, ma il gate completo su TL1 **non è stato eseguito** in questa sessione: la
verifica fatta qui è il confronto greedy i2_s vs TL1 qui sopra).

### 3.6 Benchmark

```bash
for m in i2_s tl1; do
  echo "=== $m ==="
  ./build/bin/llama-bench -m models/BitNet-b1.58-2B-4T/ggml-model-$m.gguf \
      -ngl 0 -t 4 -p 64 -n 32 -r 3 2>/dev/null | tail -6
done
```

Risultati misurati su M1 (4 thread, build verificata):

| test | i2_s | TL1 | guadagno |
|---|---:|---:|---:|
| tg32 (decode) | 15.98 ± 0.56 t/s | **22.65 ± 0.67 t/s** | ~+42% |
| pp64 (prefill) | 27.44 ± 0.54 t/s | **34.89 ± 1.48 t/s** | ~+27% |

(Valori indicativi, variano con carico sistema e configurazione BM/BK/bm.)

---

## 4. Uso tramite `setup_env.py`

`setup_env.py` è stato aggiornato per arm64:

- `COMPILER_EXTRA_ARGS["arm64"] = ["-DBITNET_ARM_TL1=ON"]`.
- `gen_code()` per `BitNet-b1.58-2B-4T` esegue:
  `utils/codegen_tl1.py --model BitNet-b1.58-2B-4T --BM 320,384,320,160 --BK 128,64,128,64 --bm 64,64,64,32`.
- `prepare_model()` con `-q tl1` su arm64: se nella model dir esiste
  `ggml-model-i2_s.gguf`, chiama `utils/convert-i2s-to-tl1.py` (invece del converter HF
  diretto, che per modelli offline-quantized avrebbe la scala sbagliata); altrimenti
  ricade sul converter HF `--outtype tl1`.

Esempio con una model dir che contiene già `ggml-model-i2_s.gguf`:

```bash
python3 setup_env.py -md models/BitNet-b1.58-2B-4T -q tl1 --quant-embd
```

Nota: `setup_env.py` con `-q i2_s` rigenera comunque header/config TL1 per la 2B-4T
(gli stessi parametri del punto 3.1), quindi l'accoppiamento binario/config/GGUF resta
coerente finché si usa la 2B-4T.

---

## 5. Modificare BM/BK/bm (retuning)

Se vuoi sperimentare altre tiling, mantieni l'ordine delle 4 shape e la consistenza:

1. Verifica i vincoli del punto 3.1 per le tue nuove terne (BM, BK, bm).
2. Rigenera:
   ```bash
   python3 utils/codegen_tl1.py --model BitNet-b1.58-2B-4T \
       --BM a,b,c,d --BK e,f,g,h --bm i,j,k,l
   ```
3. Ricompila (`cmake --build build -j 8`; solo `ggml-bitnet-lut.cpp` e link).
4. **Riconverti** l'i2_s GGUF da zero (o cancellando il vecchio `ggml-model-tl1.gguf`):
   il packer legge `include/kernel_config.ini`, quindi i pesi TL1 vengono adattati alla
   nuova config.
5. Rivalida con `diff` dei output e benchmark.

Non riusare un `ggml-model-tl1.gguf` generato con una config diversa da quella compilata
nel binario: il kernel decodificherebbe i pesi con tile sbagliate (output garbage/crash).

---

## 6. Troubleshooting / errori noti

| sintomo | causa / soluzione |
|---|---|
| `NotImplementedError: I2_S tensor ... shape [K=..., M=...], not in include/kernel_config.ini` | shape del modello diversa da quelle generate: rigenera il config/header con le shape giuste (vedi §3.1) prima di convertire |
| conversione: `TL1 round-trip mismatch` | non deve accadere; indica bug nel packer/config o tensore I2_S corrotto (controlla codice 3) |
| clang (compilazione `ggml-bitnet-lut.cpp`) sembra bloccato per minuti | `#pragma unroll` sul loop `lut_ctor` con K grande; nel template è già rimosso. Se lo riaggiungi, aspettati tempi enormi/infiniti |
| errore `GGML_BACKEND_TYPE_CPU` / `tensor->backend` non dichiarato | non reintrodurre il check nel template di `codegen_tl1.py`: questo ggml usa `ggml_tensor::buffer`, non `backend` |
| il modello TL1 non parte o va in crash con batch > 1 | succedeva col wrapper vecchio (`ne11 <= 1`); ora `ggml_bitnet_can_mul_mat`/`ggml_bitnet_mul_mat` gestiscono il loop batch. Se usi fonti non aggiornate, `-b 1 -ub 1` funziona ma il prefill è token-per-token |
| campi/output errati con TL1 | quasi sempre: GGUF TL1 convertito con config diversa da quella compilata, oppure header/kernel_config rigenerati dopo la conversione senza riconvertire |
| warning `tokenizer.ggml.pre is missing` | atteso sugli GGUF ufficiali; la patch 0005 assume `llama-bpe` (vedi `docs/macos-arm64.md`) |
| `warning: no usable GPU found` | atteso: build CPU-only (Metal non ha kernel TL1) |

---

## 7. File modificati/aggiunti in questo fork

- `utils/convert-i2s-to-tl1.py` (nuovo): converter I2_S → TL1 con verifica round-trip.
- `utils/codegen_tl1.py`: shape 2B-4T, fix `backend`, `else return`, unroll selettivo.
- `include/bitnet-lut-kernels.h`, `include/kernel_config.ini`: rigenerati per la 2B-4T.
- `src/ggml-bitnet-lut.cpp`: wrapper `ggml_bitnet_mul_mat` ARM TL1 funzionante,
  `get_wsize` corretto, supporto batch > 1.
- `setup_env.py`: TL1 ON su arm64, codegen 2B-4T corretto, conversione i2_s→tl1 in `-q tl1`.
- `docs/macos-arm64.md`: nota sul path TL1 abilitato.
- `docs/tl1-macos-arm64.md` (questo file).

Comandi/artefatti già prodotti sulla macchina:

- build in `build/` con `BITNET_ARM_TL1=ON`;
- `models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf` (210 tensori TL1, round-trip verificato).
