/* PocketAI - UEFI Boot Core (Phase 1).
 * Runs as a UEFI application with Boot Services kept alive. Not an AI runtime yet. */
#include "../uefi/uefi.h"
#include "../../core/lib/fmt.h"
#include "../../core/memory/heap.h"
#include "../../core/hardware/cpu.h"
#include "../../core/logging/log.h"
#include "../../core/filesystem/fs.h"
#include "../../runtime/tensor/tensor.h"
#include "../../runtime/model/gguf.h"
#include "../../runtime/inference/llama.h"
#include "../../runtime/inference/gemma4.h"
#include "../../runtime/operators/quant.h"
#include "../../runtime/inference/sampler.h"
#include "../../runtime/tokenizer/tokenizer.h"
#include "../../runtime/inference/chat.h"
#include "../../core/lib/sha256.h"
#include "../../core/lib/config.h"
#include "../../core/lib/telex.h"
#include "../../core/console/fbcon.h"
#include <stdarg.h>

#define POCKETAI_VERSION "0.1.0-bootcore"
#define HEAP_PAGES_WANT 16384  /* 64 MiB */

static EFI_SYSTEM_TABLE *ST;
static size_t strlen_(const char *s) { size_t n = 0; while (s[n]) n++; return n; }
static void strcpy_n(char *d, const char *s, size_t n) { size_t i = 0; if (!n) return; for (; s[i] && i + 1 < n; i++) d[i] = s[i]; d[i] = 0; }
static EFI_BOOT_SERVICES *BS;
static cpu_info_t g_cpu;
static uint64_t g_mem_total, g_mem_conv;

/* ---------------- console ---------------- */
/* Serial mirror on COM1 (raw UTF-8): lets QEMU/real serial consoles and the automated tests see everything drawn on screen. */
static inline void outb_(uint16_t port, uint8_t v) { __asm__ volatile("outb %0, %1" : : "a"(v), "Nd"(port)); }
static inline uint8_t inb_(uint16_t port) { uint8_t v; __asm__ volatile("inb %1, %0" : "=a"(v) : "Nd"(port)); return v; }
static int g_serial = 1, g_fb_on;
static void serial_putc(unsigned char c) {
    if (!g_serial) return;
    if (inb_(0x3FD) == 0xFF) { g_serial = 0; return; }                          /* no UART on this machine */
    for (int spin = 0; spin < 20000 && !(inb_(0x3FD) & 0x20); spin++) { }
    outb_(0x3F8, c);
}

/* Prints UTF-8 text. On the framebuffer console each code point is drawn with the embedded font (Vietnamese included); otherwise it is
 * converted to UCS-2 for the firmware console. The decoder keeps its state between calls because a model token can end in the middle
 * of a multi-byte character. Code points above U+FFFF and malformed bytes print as '?'. */
static void con_puts(const char *s) {
    static uint32_t cp; static int need;
    CHAR16 w[128]; int i = 0;
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s; uint32_t out = 0;
        if (c == '\n') serial_putc('\r');
        serial_putc(c);
        if (need && (c & 0xC0) == 0x80) { cp = (cp << 6) | (c & 0x3F); if (--need) continue; out = cp > 0xFFFF ? '?' : cp; }
        else {
            if (need) { need = 0; if (g_fb_on) fbcon_putc('?'); else w[i++] = '?'; }       /* truncated sequence */
            if (c < 0x80) out = c;
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; need = 1; continue; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; need = 2; continue; }
            else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; need = 3; continue; }
            else out = '?';
        }
        if (g_fb_on) { fbcon_putc(out); continue; }
        if (out == '\n') w[i++] = '\r';
        w[i++] = (CHAR16)out;
        if (i >= 122) { w[i] = 0; ST->ConOut->OutputString(ST->ConOut, w); i = 0; }
    }
    if (!g_fb_on) { w[i] = 0; if (i) ST->ConOut->OutputString(ST->ConOut, w); }
}

static void pr(const char *fmt, ...) {
    char b[512]; va_list ap; va_start(ap, fmt);
    pk_vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    con_puts(b);
}
static void color(UINTN c) { if (g_fb_on) fbcon_setattr((unsigned)c); else ST->ConOut->SetAttribute(ST->ConOut, c); }

static void log_to_console(log_level_t l, const char *line) {
    color(l >= LOG_WARN ? EFI_LIGHTRED : EFI_LIGHTGRAY); con_puts(line); con_puts("\n"); color(EFI_LIGHTGRAY);
}

static int w2a(const CHAR16 *w, char *a, size_t n) {            /* UCS-2 -> ASCII ('?' for non-ASCII) */
    size_t i = 0; for (; w[i] && i + 1 < n; i++) a[i] = w[i] < 128 ? (char)w[i] : '?';
    a[i] = 0; return (int)i;
}
static void a2w(const char *a, CHAR16 *w, size_t n) { size_t i = 0; for (; a[i] && i + 1 < n; i++) w[i] = (unsigned char)a[i]; w[i] = 0; }

/* ---------------- input ---------------- */
/* Telex input: active only while chatting (g_telex), never for lines starting with '/' (chat commands) or in scripted runs. */
static int g_telex;
static size_t common_prefix(const char *a, const char *b) {          /* bytes, ending on a character boundary */
    size_t i = 0; while (a[i] && a[i] == b[i]) i++;
    while (i && (((unsigned char)a[i] & 0xC0) == 0x80 || ((unsigned char)b[i] & 0xC0) == 0x80)) i--;
    return i;
}
static void rl_show(const char *old, const char *cur) {           /* redraws only the part of the line that changed */
    size_t k = common_prefix(old, cur);
    for (size_t e = utf8_count(old + k); e; e--) con_puts("\b \b");
    con_puts(cur + k);
}
static int readline(char *buf, size_t n) {
    char raw[512], shown[512], conv[512]; size_t rl = 0; raw[0] = shown[0] = 0;
    for (;;) {
        UINTN idx; if (g_fb_on) fbcon_cursor(1);
        BS->WaitForEvent(1, &ST->ConIn->WaitForKey, &idx);
        if (g_fb_on) fbcon_cursor(0);
        EFI_INPUT_KEY k;
        if (EFI_ERROR(ST->ConIn->ReadKeyStroke(ST->ConIn, &k))) continue;
        int changed = 0;
        if (k.UnicodeChar == '\r' || k.UnicodeChar == '\n') { con_puts("\n"); strcpy_n(buf, shown, n); return 1; }
        if (k.UnicodeChar == 8) {                                       /* backspace undoes the last key (or whole UTF-8 character) */
            if (rl) { do rl--; while (rl && ((unsigned char)raw[rl] & 0xC0) == 0x80); raw[rl] = 0; changed = 1; }
        } else if (k.ScanCode == 0x17) { con_puts("\n"); buf[0] = 0; return 0; }   /* ESC cancels line */
        else if (k.UnicodeChar >= 32 && k.UnicodeChar != 127 && rl + 4 < sizeof raw) {
            uint32_t u = k.UnicodeChar;
            if (u < 128) raw[rl++] = (char)u;
            else if (u < 0x800) { raw[rl++] = (char)(0xC0 | (u >> 6)); raw[rl++] = (char)(0x80 | (u & 0x3F)); }
            else { raw[rl++] = (char)(0xE0 | (u >> 12)); raw[rl++] = (char)(0x80 | ((u >> 6) & 0x3F)); raw[rl++] = (char)(0x80 | (u & 0x3F)); }
            raw[rl] = 0; changed = 1;
        }
        if (!changed) continue;
        if (g_telex && raw[0] != '/') telex_convert(raw, rl, conv, sizeof conv); else strcpy_n(conv, raw, sizeof conv);
        if (strlen_(conv) + 1 > n) { rl = rl ? rl - 1 : 0; raw[rl] = 0; continue; }          /* line buffer full: drop the key */
        rl_show(shown, conv); strcpy_n(shown, conv, sizeof shown);
    }
}

/* ---------------- hardware discovery ---------------- */
static const char *vendor_name(uint32_t v) {
    switch (v) { case 0x10DE: return "NVIDIA"; case 0x1002: return "AMD"; case 0x8086: return "Intel";
                 case 0x1234: return "QEMU/Bochs"; case 0x1AF4: return "Red Hat virtio"; case 0x15AD: return "VMware";
                 case 0x1B36: return "Red Hat/QEMU"; default: return "Unknown"; }
}

static void scan_memory(void) {
    UINTN size = 0, key, dsz; uint32_t dver;
    BS->GetMemoryMap(&size, NULL, &key, &dsz, &dver);
    size += 4 * dsz;
    EFI_MEMORY_DESCRIPTOR *map = heap_alloc(size);
    if (!map || EFI_ERROR(BS->GetMemoryMap(&size, map, &key, &dsz, &dver))) { LOGE("GetMemoryMap failed"); heap_free(map); return; }
    g_mem_total = g_mem_conv = 0;
    for (UINTN off = 0; off + dsz <= size; off += dsz) {
        EFI_MEMORY_DESCRIPTOR *d = (EFI_MEMORY_DESCRIPTOR *)((uint8_t *)map + off);
        uint64_t bytes = d->NumberOfPages * 4096;
        if (d->Type == EfiMemoryMappedIO || d->Type == EfiMemoryMappedIOPortSpace || d->Type == EfiReservedMemoryType || d->Type == EfiPalCode) continue;
        g_mem_total += bytes;
        if (d->Type == EfiConventionalMemory || d->Type == EfiBootServicesCode || d->Type == EfiBootServicesData || d->Type == EfiLoaderCode || d->Type == EfiLoaderData) g_mem_conv += bytes;
    }
    heap_free(map);
}

static void cmd_memory(void) {
    UINTN size = 0, key, dsz; uint32_t dver;
    BS->GetMemoryMap(&size, NULL, &key, &dsz, &dver);
    size += 4 * dsz;
    EFI_MEMORY_DESCRIPTOR *map = heap_alloc(size);
    if (!map || EFI_ERROR(BS->GetMemoryMap(&size, map, &key, &dsz, &dver))) { pr("GetMemoryMap failed\n"); heap_free(map); return; }
    static const char *names[] = { "Reserved", "LoaderCode", "LoaderData", "BootSvcCode", "BootSvcData", "RtSvcCode", "RtSvcData",
        "Conventional", "Unusable", "ACPI-Reclaim", "ACPI-NVS", "MMIO", "MMIO-Port", "PalCode", "Persistent" };
    uint64_t by_type[16] = {0}; UINTN n = size / dsz;
    for (UINTN i = 0; i < n; i++) { EFI_MEMORY_DESCRIPTOR *d = (EFI_MEMORY_DESCRIPTOR *)((uint8_t *)map + i * dsz); if (d->Type < 15) by_type[d->Type] += d->NumberOfPages * 4096; }
    pr("UEFI memory map: %u descriptors (descriptor size %u)\n", (unsigned)n, (unsigned)dsz);
    for (int t = 0; t < 15; t++) if (by_type[t]) pr("  %-13s %8llu KiB\n", names[t], (unsigned long long)(by_type[t] >> 10));
    pr("  Usable RAM (conv+boot+loader): %llu MiB, total mapped: %llu MiB\n", (unsigned long long)(g_mem_conv >> 20), (unsigned long long)(g_mem_total >> 20));
    heap_stats_t hs; heap_stats(&hs);
    pr("PocketAI heap: total %u KiB, used %u KiB, peak %u KiB, free blocks %u, check=%d\n",
       (unsigned)(hs.total >> 10), (unsigned)(hs.used >> 10), (unsigned)(hs.peak >> 10), (unsigned)hs.blocks_free, heap_check());
    heap_free(map);
}

static void cmd_pci(int gpu_only, char *gpu_summary, size_t gsz) {
    EFI_HANDLE *h = NULL; UINTN cnt = 0;
    if (EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_PCI_IO_GUID, NULL, &cnt, &h)) || !cnt) { if (!gpu_only) pr("No PCI I/O protocol handles.\n"); return; }
    int gpus = 0;
    for (UINTN i = 0; i < cnt; i++) {
        EFI_PCI_IO_PROTOCOL *pci;
        if (EFI_ERROR(BS->HandleProtocol(h[i], &EFI_PCI_IO_GUID, (void **)&pci))) continue;
        uint32_t id = 0, cls = 0; UINTN seg, bus, dev, fn;
        pci->PciRead(pci, EfiPciIoWidthUint32, 0, 1, &id);
        pci->PciRead(pci, EfiPciIoWidthUint32, 8, 1, &cls);
        pci->GetLocation(pci, &seg, &bus, &dev, &fn);
        uint32_t base = cls >> 24, sub = (cls >> 16) & 0xff;
        if (gpu_only) {
            if (base == 3 && !gpus && gpu_summary) pk_snprintf(gpu_summary, gsz, "%s [%04x:%04x]", vendor_name(id & 0xffff), id & 0xffff, id >> 16);
            if (base == 3) gpus++;
        } else {
            pr("  %02x:%02x.%x  %04x:%04x  class %02x%02x  %s%s\n", (unsigned)bus, (unsigned)dev, (unsigned)fn, id & 0xffff, id >> 16, base, sub,
               vendor_name(id & 0xffff), base == 3 ? "  <-- display controller" : "");
        }
    }
    if (gpu_only && gpus > 1 && gpu_summary) { size_t l = 0; while (gpu_summary[l]) l++; pk_snprintf(gpu_summary + l, gsz - l, " (+%d more)", gpus - 1); }
    BS->FreePool(h);
}

/* ---------------- storage ---------------- */
static int open_root(EFI_HANDLE h, EFI_FILE_PROTOCOL **root) {
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *fs;
    if (EFI_ERROR(BS->HandleProtocol(h, &EFI_SIMPLE_FILE_SYSTEM_GUID, (void **)&fs))) return -1;
    return EFI_ERROR(fs->OpenVolume(fs, root)) ? -1 : 0;
}

static void list_dir(EFI_FILE_PROTOCOL *dir, int max) {
    char *buf = heap_alloc(1024); if (!buf) return;
    int shown = 0;
    for (;;) {
        UINTN sz = 1024;
        if (EFI_ERROR(dir->Read(dir, &sz, buf)) || sz == 0) break;
        EFI_FILE_INFO *fi = (EFI_FILE_INFO *)buf; char name[96]; w2a(fi->FileName, name, sizeof name);
        if (shown++ >= max) { pr("    ...\n"); break; }
        if (fi->Attribute & EFI_FILE_DIRECTORY) pr("    <DIR>      %s\n", name); else pr("    %9llu  %s\n", (unsigned long long)fi->FileSize, name);
    }
    heap_free(buf);
}

static void cmd_storage(void) {
    EFI_HANDLE *h = NULL; UINTN cnt = 0;
    if (EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_SIMPLE_FILE_SYSTEM_GUID, NULL, &cnt, &h)) || !cnt) { pr("No FAT volumes found.\n"); return; }
    pr("%u FAT volume(s):\n", (unsigned)cnt);
    for (UINTN i = 0; i < cnt; i++) {
        EFI_FILE_PROTOCOL *root;
        if (open_root(h[i], &root)) { pr("  vol%u: cannot open\n", (unsigned)i); continue; }
        pr("  vol%u root:\n", (unsigned)i);
        list_dir(root, 24);
        root->Close(root);
    }
    BS->FreePool(h);
}

/* Reads a whole file (up to maxlen) from any FAT volume into heap memory. Caller heap_free()s it. */
static char *read_file(const char *path, size_t *outlen) {
    EFI_HANDLE *h = NULL; UINTN cnt = 0; CHAR16 wp[160]; a2w(path, wp, 160);
    if (EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_SIMPLE_FILE_SYSTEM_GUID, NULL, &cnt, &h))) return NULL;
    char *data = NULL;
    for (UINTN i = 0; i < cnt && !data; i++) {
        EFI_FILE_PROTOCOL *root, *f;
        if (open_root(h[i], &root)) continue;
        if (!EFI_ERROR(root->Open(root, &f, wp, EFI_FILE_MODE_READ, 0))) {
            UINTN isz = 512; EFI_FILE_INFO *fi = heap_alloc(isz);
            if (fi && !EFI_ERROR(f->GetInfo(f, &EFI_FILE_INFO_GUID, &isz, fi)) && !(fi->Attribute & EFI_FILE_DIRECTORY) && fi->FileSize < (1u << 20)) {
                UINTN sz = (UINTN)fi->FileSize; data = heap_alloc(sz + 1);
                if (data && !EFI_ERROR(f->Read(f, &sz, data))) { data[sz] = 0; *outlen = sz; } else { heap_free(data); data = NULL; }
            }
            heap_free(fi); f->Close(f);
        }
        root->Close(root);
    }
    BS->FreePool(h);
    return data;
}

static unsigned char *uefi_read_file(const char *path, size_t *len) { return (unsigned char *)read_file(path, len); }
static const fs_ops_t g_fs = { uefi_read_file };

/* ---------------- commands ---------------- */
static char g_gpu[96] = "none detected (no PCI display controller)";

static void banner(void) {
    color(EFI_CYAN); pr("POCKETAI PORTABLE AI RUNTIME  v" POCKETAI_VERSION "\n"); color(EFI_LIGHTGRAY);
}

static void cmd_info(void) {
    pr("\nSystem Information\n");
    pr("  CPU:     %s\n", g_cpu.brand[0] ? g_cpu.brand : "unknown");
    pr("           %s fam %u model %u step %u%s, best SIMD: %s\n", g_cpu.vendor, g_cpu.family, g_cpu.model, g_cpu.stepping, g_cpu.hypervisor ? " (virtualized)" : "", cpu_best_simd(&g_cpu));
    pr("           SSE2=%u SSE4.2=%u AVX=%u AVX2=%u FMA=%u AVX512F=%u (OS-enabled: AVX=%u AVX512=%u)\n", g_cpu.sse2, g_cpu.sse42, g_cpu.avx, g_cpu.avx2, g_cpu.fma, g_cpu.avx512f, g_cpu.os_avx, g_cpu.os_avx512);
    pr("  RAM:     %llu MiB usable by UEFI (%llu MiB mapped)\n", (unsigned long long)(g_mem_conv >> 20), (unsigned long long)(g_mem_total >> 20));
    pr("  GPU:     %s\n", g_gpu);
    EFI_GRAPHICS_OUTPUT_PROTOCOL *gop = NULL;
    if (!EFI_ERROR(BS->LocateProtocol(&EFI_GOP_GUID, NULL, (void **)&gop)) && gop && gop->Mode && gop->Mode->Info)
        pr("  Display: GOP %ux%u framebuffer @ 0x%llx\n", gop->Mode->Info->HorizontalResolution, gop->Mode->Info->VerticalResolution, (unsigned long long)gop->Mode->FrameBufferBase);
    else pr("  Display: no GOP (text console only)\n");
    EFI_HANDLE *h = NULL; UINTN cnt = 0;
    if (!EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_SIMPLE_FILE_SYSTEM_GUID, NULL, &cnt, &h))) { pr("  Storage: %u FAT volume(s) visible\n", (unsigned)cnt); BS->FreePool(h); }
    else pr("  Storage: none\n");
    char vend[64]; w2a(ST->FirmwareVendor, vend, sizeof vend);
    pr("  UEFI:    %s, spec %u.%u, firmware %s rev 0x%x\n", "UEFI", ST->Hdr.Revision >> 16, (ST->Hdr.Revision & 0xffff) / 10, vend, ST->FirmwareRevision);
}

static void cmd_help(void) {
    pr("Commands:\n  help           this text\n  info           CPU / RAM / GPU / display / storage / UEFI\n  memory         UEFI memory map + PocketAI heap\n"
       "  storage        list FAT volumes (root directory)\n  pci            list PCI devices (display controllers marked)\n"
       "  cat <path>     print a text file, e.g. cat \\POCKETAI\\TEST.TXT\n  heaptest       stress the PocketAI heap allocator\n"
       "  gen <path> <n> <prompt>  generate n tokens (greedy) with a llama-arch GGUF\n  avx [on|off]   enable/disable the AVX2 Q8_0 kernel (default off)\n  models         list .gguf files in \\POCKETAI\\MODELS\n  verify [m]     SHA-256 check of a model (or all) against MODELS\\SHA256SUMS.TXT\n  config         show active configuration\n  talk [m]       interactive multi-turn chat (default model from config)\n  menu           numbered model menu\n  chat <path> <n> <message>  same, wrapped in the SmolLM2 ChatML template\n  reboot         cold reset the machine\n  shutdown       power off\n  exit           return to firmware / UEFI shell\n");
}

static void cmd_gguf(const char *path) {
    size_t len; unsigned char *buf = *path ? g_fs.read_file(path, &len) : NULL;
    if (!buf) { pr("gguf: cannot read '%s' (files >= 1 MiB are not supported yet)\n", path); return; }
    gguf_info_t in; gguf_tensor_t *t = heap_alloc(64 * sizeof *t);
    int rc = t ? gguf_parse(buf, len, &in, t, 64) : GGUF_E_LIMIT;
    if (rc) pr("gguf: %s\n", gguf_strerror(rc));
    else {
        pr("GGUF v%u  arch='%s' name='%s'  kv=%u tensors=%u  align=%u data@%u\n", in.version, in.arch, in.name, (unsigned)in.kv_count, (unsigned)in.tensor_count, (unsigned)in.alignment, (unsigned)in.data_offset);
        for (uint32_t i = 0; i < in.n_tensors_stored; i++) {
            pr("  %-24s %-5s [", t[i].name, gguf_type_name(t[i].type));
            for (uint32_t d = 0; d < t[i].n_dims; d++) pr(d ? ",%u" : "%u", (unsigned)t[i].dims[d]);
            pr("] %u bytes @%u\n", (unsigned)gguf_tensor_bytes(&t[i]), (unsigned)t[i].offset);
        }
        /* First 2-D F32 tensor that fits in the file: run a real mat-vec with PocketAI's tensor engine. */
        for (uint32_t i = 0; i < in.n_tensors_stored; i++) if (t[i].type == 0 && t[i].n_dims == 2 && t[i].dims[0] <= 64 && t[i].dims[1] <= 64) {
            uint64_t at = in.data_offset + t[i].offset, nb = gguf_tensor_bytes(&t[i]);
            if (at + nb > len) continue;
            int cols = (int)t[i].dims[0], rows = (int)t[i].dims[1]; float x[64], y[64]; mat_t w = { rows, cols, (float *)(buf + at) };
            for (int k = 0; k < cols; k++) x[k] = 1.0f;
            mat_vec(y, &w, x);
            pr("  mat_vec(%s, ones) ->", t[i].name); for (int r = 0; r < rows && r < 8; r++) pr(" %d", (int)y[r]); pr("\n");
            break;
        }
    }
    heap_free(t); heap_free(buf);
}

/* Largest single block of free (EfiConventionalMemory) RAM in MiB: the biggest file load_big() can possibly place. */
static unsigned largest_free_mib(void) {
    UINTN size = 0, key, dsz; uint32_t dver; BS->GetMemoryMap(&size, NULL, &key, &dsz, &dver); size += 8 * dsz;
    EFI_MEMORY_DESCRIPTOR *map = heap_alloc(size); uint64_t best = 0;
    if (map && !EFI_ERROR(BS->GetMemoryMap(&size, map, &key, &dsz, &dver)))
        for (UINTN off = 0; off + dsz <= size; off += dsz) { EFI_MEMORY_DESCRIPTOR *d = (EFI_MEMORY_DESCRIPTOR *)((uint8_t *)map + off); if (d->Type == EfiConventionalMemory && d->NumberOfPages > best) best = d->NumberOfPages; }
    heap_free(map); return (unsigned)(best >> 8);
}

/* Loads a (possibly large) file into page-allocated memory, in 4 MiB reads. Returns base or NULL; *pages for FreePages. */
static uint8_t *load_big(const char *path, size_t *outlen, UINTN *pages) {
    EFI_HANDLE *h = NULL; UINTN cnt = 0; CHAR16 wp[160]; a2w(path, wp, 160);
    if (EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_SIMPLE_FILE_SYSTEM_GUID, NULL, &cnt, &h))) return NULL;
    uint8_t *data = NULL;
    for (UINTN i = 0; i < cnt && !data; i++) {
        EFI_FILE_PROTOCOL *root, *f;
        if (open_root(h[i], &root)) continue;
        if (!EFI_ERROR(root->Open(root, &f, wp, EFI_FILE_MODE_READ, 0))) {
            UINTN isz = 512; EFI_FILE_INFO *fi = heap_alloc(isz);
            if (fi && !EFI_ERROR(f->GetInfo(f, &EFI_FILE_INFO_GUID, &isz, fi)) && !(fi->Attribute & EFI_FILE_DIRECTORY) && fi->FileSize > 0) {
                UINTN sz = (UINTN)fi->FileSize, np = (sz + 4095) / 4096; EFI_PHYSICAL_ADDRESS a;
                EFI_STATUS as_ = BS->AllocatePages(AllocateAnyPages, EfiLoaderData, np, &a);
                if (EFI_ERROR(as_)) pr("load: cannot allocate %u MiB contiguous (status 0x%x); largest free block is %u MiB - give the machine/VM more RAM\n", (unsigned)(sz >> 20), (unsigned)(as_ & 0xffff), largest_free_mib());
                else {
                    uint8_t *p = (uint8_t *)(uintptr_t)a; UINTN done = 0; int ok = 1;
                    while (done < sz) { UINTN c = sz - done > (4u << 20) ? (4u << 20) : sz - done; EFI_STATUS rs_ = f->Read(f, &c, p + done); if (EFI_ERROR(rs_) || c == 0) { pr("load: read failed at %u MiB (status 0x%x)\n", (unsigned)(done >> 20), (unsigned)(rs_ & 0xffff)); ok = 0; break; } done += c; }
                    if (ok) { data = p; *outlen = sz; *pages = np; } else BS->FreePages(a, np);
                }
            }
            heap_free(fi); f->Close(f);
        }
        root->Close(root);
    }
    BS->FreePool(h);
    return data;
}

static uint64_t rdtsc(void) { uint32_t lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((uint64_t)hi << 32) | lo; }

/* gen <path> <ntokens> <prompt...> : greedy generation with the llama runtime. */
static void cmd_gen(char *arg, int chat) {
    char *path = arg; while (*arg && *arg != ' ') arg++; if (*arg) *arg++ = 0; while (*arg == ' ') arg++;
    int ntok = 0; while (*arg >= '0' && *arg <= '9') ntok = ntok * 10 + (*arg++ - '0'); while (*arg == ' ') arg++;
    if (!*path || ntok <= 0) { pr("usage: gen <path> <ntokens> <prompt>\n"); return; }
    size_t flen; UINTN fpages; uint8_t *file = load_big(path, &flen, &fpages);
    if (!file) { pr("gen: cannot load '%s'\n", path); return; }
    pr("loaded %u KiB\n", (unsigned)(flen >> 10));
    gguf_info_t *info = heap_alloc(sizeof *info); gguf_tensor_t *ts = NULL; llama_t *m = heap_alloc(sizeof *m); tokenizer_t *tk = heap_alloc(sizeof *tk);
    int *ids = NULL, loaded = 0, tok_ok = 0;
    if (!info || !m || !tk) { pr("gen: out of memory\n"); goto done; }
    int rc = gguf_parse(file, flen, info, NULL, 0);
    if (rc) { pr("gen: %s\n", gguf_strerror(rc)); goto done; }
    ts = heap_alloc((size_t)info->tensor_count * sizeof *ts);
    if (!ts || (rc = gguf_parse(file, flen, info, ts, (size_t)info->tensor_count))) { pr("gen: %s\n", ts ? gguf_strerror(rc) : "out of memory"); goto done; }
    if (llama_load(m, file, flen, info, ts, info->n_tensors_stored, 512)) { pr("gen: %s\n", llama_error()); goto done; }
    loaded = 1;
    if (tok_init(tk, file, flen, info)) { pr("gen: no usable tokenizer in file\n"); goto done; }
    tok_ok = 1;
    pr("model '%s': dim %d layers %d heads %d/%d vocab %d ctx %d (tokenizer: %s)\n", info->name, m->dim, m->n_layers, m->n_heads, m->n_kv_heads, m->vocab, m->ctx, tk->bpe ? "byte-level BPE" : "greedy longest-match");
    ids = heap_alloc((size_t)m->ctx * sizeof(int));
    if (!ids) { pr("gen: out of memory\n"); goto done; }
    int np = 0; if (tk->add_bos && tk->bos >= 0) ids[np++] = tk->bos;
    static const char T1[] = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n";
    static const char T2[] = "<|im_end|>\n<|im_start|>assistant\n";
    char *full = arg;
    if (chat) {                                   /* ChatML template used by SmolLM2-Instruct */
        size_t la = strlen_(arg); full = heap_alloc(sizeof T1 + la + sizeof T2);
        if (!full) { pr("gen: out of memory\n"); goto done; }
        char *w = full; for (const char *s = T1; *s; s++) *w++ = *s; for (const char *s = arg; *s; s++) *w++ = *s; for (const char *s = T2; *s; s++) *w++ = *s; *w = 0;
    }
    int n = tok_encode(tk, full, strlen_(full), ids + np, m->ctx - np);
    if (chat) heap_free(full);
    if (n < 0) { pr("gen: prompt cannot be tokenized / too long\n"); goto done; }
    np += n; if (np == 0) ids[np++] = 0;
    BS->Stall(50000); uint64_t t0 = rdtsc(); BS->Stall(50000); uint64_t tps = (rdtsc() - t0) * 10;       /* ticks per second (~) */
    uint64_t start = rdtsc(); float *lg = NULL; int pos = 0;
    for (; pos < np; pos++) { lg = llama_forward(m, ids[pos], pos); if (!lg) break; }
    uint64_t t_prefill = rdtsc() - start; sampler_t sp; sampler_init(&sp, 0.0f, 0, 1);
    pr("prompt (%d tokens): %s", np, arg); color(EFI_LIGHTGREEN); pr(" |");
    int gen = 0, gids[16]; uint64_t g0 = rdtsc();
    while (lg && gen < ntok && pos < m->ctx) {
        int next = sampler_pick(&sp, lg, m->vocab); if (next == tk->eos) break;
        char piece[64]; tok_decode(tk, next, piece, sizeof piece); pr("%s", piece); if (gen < 16) gids[gen] = next; gen++;
        lg = llama_forward(m, next, pos++);
    }
    color(EFI_LIGHTGRAY);
    pr("\n[ids:"); for (int i = 0; i < gen && i < 16; i++) pr(" %d", gids[i]);
    uint64_t gt = rdtsc() - g0; unsigned gms = tps ? (unsigned)(gt * 1000 / tps) : 0, pms = tps ? (unsigned)(t_prefill * 1000 / tps) : 0;
    pr("\n[%d prompt tok in %u ms, %d generated tok in %u ms = %u.%02u tok/s (TSC est.)]\n", np, pms, gen, gms, gms ? (unsigned)(gen * 1000 / gms) : 0, gms ? (unsigned)((gen * 100000 / gms) % 100) : 0);
done:
    heap_free(ids); if (tok_ok) tok_free(tk); if (loaded) llama_free(m); heap_free(ts); heap_free(tk); heap_free(m); heap_free(info);
    BS->FreePages((EFI_PHYSICAL_ADDRESS)(uintptr_t)file, fpages);
}

/* avx [on|off|status]: AVX2+FMA+F16C Q8_0 kernel. 'on' enables YMM state itself if firmware left it off (ring 0 only). */
static void cmd_avx(const char *arg) {
    if (arg[0] == 'o' && arg[1] == 'n') {
        if (!(g_cpu.avx2 && g_cpu.fma && g_cpu.f16c)) { pr("avx: CPU lacks AVX2/FMA/F16C\n"); return; }
        if (!g_cpu.os_avx) {
            pr("avx: YMM state is off (firmware); enabling CR4.OSXSAVE + XCR0 AVX\n");
            if (!cpu_enable_avx_ring0(&g_cpu)) { pr("avx: could not enable YMM state; staying scalar\n"); return; }
        }
        quant_set_avx2(1);
    } else if (arg[0] == 'o' && arg[1] == 'f') quant_set_avx2(0);
    pr("avx: kernel=%s  CPU avx2=%u fma=%u f16c=%u  OS/firmware YMM state=%u\n", quant_avx2_enabled() ? "AVX2+FMA" : "scalar", g_cpu.avx2, g_cpu.fma, g_cpu.f16c, g_cpu.os_avx);
}

static void cmd_tensortest(void) {
    float s[4] = { 1, 2, 3, 4 }; softmax(s, 4);
    float e = pk_expf(1.0f), sum = s[0] + s[1] + s[2] + s[3];
    int ok = e > 2.71827f && e < 2.71829f && sum > 0.9999f && sum < 1.0001f;
    pr("tensortest: exp(1)=%d.%06d softmax_sum_x1e6=%d -> %s\n", (int)e, (int)((e - (int)e) * 1000000), (int)(sum * 1000000), ok ? "PASS" : "FAIL");
}

static void cmd_heaptest(void) {
    void *p[64]; int ok = 1;
    for (int i = 0; i < 64; i++) { p[i] = heap_alloc(1000 + (size_t)i * 37); if (!p[i]) ok = 0; else { uint8_t *q = p[i]; for (int j = 0; j < 1000; j++) q[j] = (uint8_t)(i + j); } }
    for (int i = 0; i < 64; i += 2) heap_free(p[i]);
    for (int i = 1; i < 64; i += 2) { uint8_t *q = p[i]; for (int j = 0; j < 1000; j++) if (q[j] != (uint8_t)(i + j)) ok = 0; heap_free(p[i]); }
    pr("heaptest: %s, heap_check=%d\n", ok ? "PASS" : "FAIL", heap_check());
}

static int strcmp_(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return (unsigned char)*a - (unsigned char)*b; }

/* ---------------- product layer (TASK 005): config, model list, integrity check, interactive chat, menu ---------------- */
static config_t g_cfg;
static char *g_script_p; static int g_script_on;                                  /* AUTORUN cursor: commands that read input (talk/menu) consume following lines */

static void cfg_load(void) {
    size_t n; char *t = read_file("\\POCKETAI\\CONFIG\\POCKETAI.CFG", &n);
    if (!t) { config_parse(&g_cfg, "", 0); pr("config: \\POCKETAI\\CONFIG\\POCKETAI.CFG not found, using defaults\n"); return; }
    config_parse(&g_cfg, t, n); heap_free(t);
    pr("config: %d setting(s) loaded%s\n", g_cfg.n, g_cfg.dropped ? " (some lines ignored)" : "");
}

static void cmd_config(void) {
    pr("Active settings (file values; defaults in brackets):\n");
    pr("  model      = %s   [first .gguf in \\POCKETAI\\MODELS]\n", config_get(&g_cfg, "model", ""));
    pr("  autostart  = %s   [menu]  (menu | shell)\n", config_get(&g_cfg, "autostart", "menu"));
    pr("  tokens     = %ld   [128]   max tokens per reply\n", config_get_int(&g_cfg, "tokens", 128, 1, 4096));
    pr("  ctx        = %ld   [512]   context length (KV cache)\n", config_get_int(&g_cfg, "ctx", 512, 64, 4096));
    pr("  avx        = %s   [off]  (off | on)\n", config_get(&g_cfg, "avx", "off"));
    pr("  verify     = %s   [on]   (on | off)  SHA-256 check against MODELS\\SHA256SUMS.TXT\n", config_get(&g_cfg, "verify", "on"));
    pr("  temp_pct   = %ld   [0]     sampling temperature x100 (0 = greedy)\n", config_get_int(&g_cfg, "temp_pct", 0, 0, 300));
    pr("  top_k      = %ld   [0]\n", config_get_int(&g_cfg, "top_k", 0, 0, 1000));
    pr("  system     = %s\n", config_get(&g_cfg, "system", "(SmolLM default)"));
}

static int cfg_wants_avx(void) {
    const char *v = config_get(&g_cfg, "avx", "off");
    return v[0] == 'o' && v[1] == 'n' && !v[2];
}

/* Next input line: from the AUTORUN script if one is running (blank lines skipped), else from the keyboard. */
static int get_line(char *buf, size_t n) {
    if (g_script_on) {
        while (g_script_p && *g_script_p) {
            char *p = g_script_p, *e = p; while (*e && *e != '\n' && *e != '\r') e++;
            size_t l = (size_t)(e - p); if (l >= n) l = n - 1;
            for (size_t i = 0; i < l; i++) buf[i] = p[i];
            buf[l] = 0; while (*e == '\n' || *e == '\r') e++; g_script_p = e;
            if (l) { pr("%s\n", buf); return 1; }
        }
        buf[0] = 0; return 0;                                 /* script exhausted: never block on the keyboard in scripted runs */
    }
    return readline(buf, n);
}

#define MAX_MODELS 16
static char g_mname[MAX_MODELS][48]; static uint64_t g_msize[MAX_MODELS];

static int list_models(void) {
    EFI_HANDLE *h = NULL; UINTN cnt = 0; int n = 0; CHAR16 wp[64]; a2w("\\POCKETAI\\MODELS", wp, 64);
    if (EFI_ERROR(BS->LocateHandleBuffer(ByProtocol, &EFI_SIMPLE_FILE_SYSTEM_GUID, NULL, &cnt, &h))) return 0;
    char *buf = heap_alloc(1024);
    for (UINTN i = 0; i < cnt && !n && buf; i++) {
        EFI_FILE_PROTOCOL *root, *d;
        if (open_root(h[i], &root)) continue;
        if (!EFI_ERROR(root->Open(root, &d, wp, EFI_FILE_MODE_READ, 0))) {
            for (;;) {
                UINTN sz = 1024; if (EFI_ERROR(d->Read(d, &sz, buf)) || sz == 0) break;
                EFI_FILE_INFO *fi = (EFI_FILE_INFO *)buf; char nm[48]; w2a(fi->FileName, nm, sizeof nm);
                size_t l = strlen_(nm);
                if ((fi->Attribute & EFI_FILE_DIRECTORY) || l < 6 || n >= MAX_MODELS) continue;
                const char *x = nm + l - 5; if (x[0] != '.' || (x[1] | 32) != 'g' || (x[2] | 32) != 'g' || (x[3] | 32) != 'u' || (x[4] | 32) != 'f') continue;
                for (size_t k = 0; k <= l; k++) g_mname[n][k] = nm[k];
                g_msize[n++] = fi->FileSize;
            }
            d->Close(d);
        }
        root->Close(root);
    }
    heap_free(buf); BS->FreePool(h);
    return n;
}

static void cmd_models(void) {
    int n = list_models();
    if (!n) { pr("No .gguf files in \\POCKETAI\\MODELS\n"); return; }
    for (int i = 0; i < n; i++) pr("  %d) %-44s %6llu MiB\n", i + 1, g_mname[i], (unsigned long long)(g_msize[i] >> 20));
}

static void model_path(const char *name, char *out, size_t n) {
    int has_sep = 0; for (const char *s = name; *s; s++) if (*s == '\\' || *s == '/') has_sep = 1;
    pk_snprintf(out, n, has_sep ? "%s" : "\\POCKETAI\\MODELS\\%s", name);
}

/* 1 = hash matches manifest, 0 = MISMATCH, -1 = no manifest / no entry for this file */
static int verify_image(const char *path, const uint8_t *file, size_t len) {
    size_t mlen; char *man = read_file("\\POCKETAI\\MODELS\\SHA256SUMS.TXT", &mlen); char want[65];
    int have = man && manifest_lookup(man, mlen, path, want);
    heap_free(man);
    sha256_t c; sha256_init(&c);
    for (size_t o = 0; o < len; o += (16u << 20)) { size_t k = len - o < (16u << 20) ? len - o : (16u << 20); sha256_update(&c, file + o, k); }
    uint8_t d[32]; char got[65]; sha256_final(&c, d); sha256_hex(d, got);
    pr("sha256 %s\n", got);
    if (!have) { pr("  (no entry for %s in \\POCKETAI\\MODELS\\SHA256SUMS.TXT)\n", path_basename(path)); return -1; }
    if (hex_equal(got, want)) { color(EFI_LIGHTGREEN); pr("  integrity OK\n"); color(EFI_LIGHTGRAY); return 1; }
    color(EFI_LIGHTRED); pr("  MISMATCH, expected %s\n", want); color(EFI_LIGHTGRAY); return 0;
}

static void cmd_verify(char *arg) {
    char path[96];
    int n = 1, all = !*arg; if (all) n = list_models();
    if (!n) { pr("verify: no models\n"); return; }
    for (int i = 0; i < n; i++) {
        if (all) model_path(g_mname[i], path, sizeof path); else model_path(arg, path, sizeof path);
        size_t len; UINTN pg; uint8_t *f = load_big(path, &len, &pg);
        if (!f) { pr("verify: cannot load '%s'\n", path); continue; }
        pr("%s (%u MiB)\n", path, (unsigned)(len >> 20)); verify_image(path, f, len);
        BS->FreePages((EFI_PHYSICAL_ADDRESS)(uintptr_t)f, pg);
    }
}

/* talk <path>: interactive multi-turn chat. The KV cache persists between turns; /reset clears it, /exit leaves. */
static void talk(const char *path) {
    size_t flen; UINTN fpages; uint8_t *file = load_big(path, &flen, &fpages);
    if (!file) { pr("talk: cannot load '%s'\n", path); return; }
    pr("loaded %u MiB from %s\n", (unsigned)(flen >> 20), path);
    gguf_info_t *info = heap_alloc(sizeof *info); gguf_tensor_t *ts = NULL; llama_t *m = heap_alloc(sizeof *m); g4_t *g = heap_alloc(sizeof *g); tokenizer_t *tk = heap_alloc(sizeof *tk);
    int *ids = NULL, loaded = 0, is_g4 = 0, ctxn = 0, vocab = 0, stop2 = -1, tok_ok = 0, rc;
    char *turn = NULL;
    if (!info || !m || !g || !tk) { pr("talk: out of memory\n"); goto done; }
    if (config_get(&g_cfg, "verify", "on")[1] == 'n') {                           /* "on" */
        int v = verify_image(path, file, flen);
        if (v == 0) { pr("talk: refusing to load a model whose SHA-256 does not match the manifest (set verify=off to override)\n"); goto done; }
    }
    if ((rc = gguf_parse(file, flen, info, NULL, 0))) { pr("talk: %s\n", gguf_strerror(rc)); goto done; }
    ts = heap_alloc((size_t)info->tensor_count * sizeof *ts);
    if (!ts || (rc = gguf_parse(file, flen, info, ts, (size_t)info->tensor_count))) { pr("talk: %s\n", ts ? gguf_strerror(rc) : "out of memory"); goto done; }
    int ctx = (int)config_get_int(&g_cfg, "ctx", 512, 64, 4096), maxtok = (int)config_get_int(&g_cfg, "tokens", 128, 1, 4096);
    is_g4 = !strcmp_(info->arch, "gemma4");
    if (is_g4) { if (g4_load(g, file, flen, info, ts, info->n_tensors_stored, ctx)) { pr("talk: %s\n", g4_error()); g4_free(g); goto done; } ctxn = g->ctx; vocab = g->vocab; }
    else { if (llama_load(m, file, flen, info, ts, info->n_tensors_stored, ctx)) { pr("talk: %s\n", llama_error()); goto done; } ctxn = m->ctx; vocab = m->vocab; }
    loaded = 1;
#define FWD(t_, p_) (is_g4 ? g4_forward(g, (t_), (p_)) : llama_forward(m, (t_), (p_)))
    if (tok_init(tk, file, flen, info)) { pr("talk: no usable tokenizer in file\n"); goto done; }
    tok_ok = 1; if (is_g4) stop2 = tok_lookup(tk, "<turn|>", 7);                 /* Gemma ends a reply with <turn|> */
    ids = heap_alloc((size_t)ctxn * sizeof(int)); turn = heap_alloc(2048);
    if (!ids || !turn) { pr("talk: out of memory\n"); goto done; }
    const char *sys = config_get(&g_cfg, "system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    BS->Stall(50000); uint64_t t0 = rdtsc(); BS->Stall(50000); uint64_t tps = (rdtsc() - t0) * 10;
    sampler_t sp; sampler_init(&sp, (float)config_get_int(&g_cfg, "temp_pct", 0, 0, 300) / 100.0f, (int)config_get_int(&g_cfg, "top_k", 0, 0, 1000), (uint32_t)(rdtsc() | 1));
    color(EFI_CYAN); pr("\n%s  |  ctx %d, up to %d tokens/reply, kernel %s\n", info->name, ctxn, maxtok, quant_avx2_enabled() ? "AVX2" : "scalar"); color(EFI_LIGHTGRAY);
    pr("Type a message. /reset clears the conversation, /exit leaves chat.\n");
    g_telex = config_get(&g_cfg, "telex", "on")[1] == 'n';
    pr(g_telex ? "Telex input is ON: type tieengs Vieetj for tiếng Việt (a mark key twice undoes it). /telex off switches it off.\n" : "Telex input is off. /telex on enables it.\n");
    int pos = 0, first = 1; char line[400];
    for (;;) {
        color(EFI_YELLOW); pr("\nyou> "); color(EFI_LIGHTGRAY);
        if (!get_line(line, sizeof line) || !line[0]) { if (g_script_on) break; continue; }
        if (!strcmp_(line, "/exit") || !strcmp_(line, "/quit")) break;
        if (!strcmp_(line, "/telex on") || !strcmp_(line, "/telex off")) { g_telex = line[7] == 'o' && line[8] == 'n'; pr("(Telex %s)\n", g_telex ? "on" : "off"); continue; }
        if (!strcmp_(line, "/reset")) { pos = 0; first = 1; pr("(conversation cleared)\n"); continue; }
        int l = is_g4 ? chat_format_turn_gemma(turn, 2048, line) : chat_format_turn(turn, 2048, first ? sys : NULL, line);
        if (l < 0) { pr("(message too long)\n"); continue; }
        int np = 0; if (first && tk->add_bos && tk->bos >= 0) ids[np++] = tk->bos;
        int n = tok_encode(tk, turn, (size_t)l, ids + np, ctxn - pos - np);
        if (n < 0 || pos + np + n + 8 > ctxn) { pr("(context full - type /reset)\n"); continue; }
        np += n; first = 0;
        uint64_t s0 = rdtsc(); float *lg = NULL;
        for (int i = 0; i < np; i++) { lg = FWD(ids[i], pos++); if (!lg) break; }
        uint64_t pre = rdtsc() - s0; color(EFI_LIGHTGREEN); pr("bot> "); uint64_t g0 = rdtsc(); int gen = 0, stopped_eos = 0;
        while (lg && gen < maxtok && pos < ctxn - 4) {
            int next = sampler_pick(&sp, lg, vocab); if (next == tk->eos || next == stop2) { stopped_eos = 1; break; }
            char piece[64]; tok_decode(tk, next, piece, sizeof piece); pr("%s", piece); gen++;
            lg = FWD(next, pos++);
        }
        color(EFI_LIGHTGRAY);
        if (lg && pos < ctxn - 2) {                                                /* close the assistant turn so the next one is well-formed */
            lg = FWD(stop2 >= 0 ? stop2 : tk->eos, pos++); int nl[4]; int k = tok_encode(tk, "\n", 1, nl, 4);
            for (int i = 0; i < k && lg && pos < ctxn; i++) lg = FWD(nl[i], pos++);
        }
        uint64_t gt = rdtsc() - g0; unsigned gms = tps ? (unsigned)(gt * 1000 / tps) : 0, pms = tps ? (unsigned)(pre * 1000 / tps) : 0;
        pr("\n[%d prompt tok %u ms | %d tok in %u ms = %u.%02u tok/s%s | ctx %d/%d]\n", np, pms, gen, gms, gms ? (unsigned)(gen * 1000 / gms) : 0, gms ? (unsigned)((gen * 100000 / gms) % 100) : 0, stopped_eos ? "" : " (token limit)", pos, ctxn);
    }
    g_telex = 0; pr("Left chat.\n");
done:
    heap_free(turn); heap_free(ids); if (tok_ok) tok_free(tk); if (loaded) { if (is_g4) g4_free(g); else llama_free(m); } heap_free(ts); heap_free(tk); heap_free(m); heap_free(g); heap_free(info);
#undef FWD
    BS->FreePages((EFI_PHYSICAL_ADDRESS)(uintptr_t)file, fpages);
}

static void cmd_talk(char *arg) {
    char path[96];
    if (!*arg) { const char *c = config_get(&g_cfg, "model", ""); if (*c) arg = (char *)c; else if (list_models()) arg = g_mname[0]; }
    if (!*arg) { pr("talk: no model found. Put a .gguf in \\POCKETAI\\MODELS\n"); return; }
    model_path(arg, path, sizeof path); talk(path);
}

/* Numbered model menu; Enter picks the configured/first model, 0 or 's' drops to the shell. Returns after one chat session. */
static void cmd_menu(void) {
    int n = list_models();
    color(EFI_CYAN); pr("\n=== POCKETAI MENU ===\n"); color(EFI_LIGHTGRAY);
    if (!n) { pr("No models found in \\POCKETAI\\MODELS. Copy a llama-architecture .gguf there (see docs/USB.md).\n"); return; }
    const char *cm = config_get(&g_cfg, "model", ""); int def = 0;
    for (int i = 0; i < n; i++) if (*cm && !strcmp_(path_basename(cm), g_mname[i])) def = i;
    for (int i = 0; i < n; i++) pr("  %d) %-44s %6llu MiB%s\n", i + 1, g_mname[i], (unsigned long long)(g_msize[i] >> 20), i == def ? "  [default]" : "");
    pr("  0) shell\nChoose [%d]: ", def + 1);
    char line[32]; if (!get_line(line, sizeof line)) return;
    int sel = line[0] ? 0 : def + 1; for (const char *s = line; *s >= '0' && *s <= '9'; s++) sel = sel * 10 + (*s - '0');
    if (sel < 1 || sel > n) { pr("-> shell\n"); return; }
    char path[96], name[48]; for (int k = 0; k < 48; k++) name[k] = g_mname[sel - 1][k];
    model_path(name, path, sizeof path); talk(path);
}

/* returns 1 to exit */
static int run_command(char *line) {
    while (*line == ' ') line++;
    if (!*line) return 0;
    char *arg = line; while (*arg && *arg != ' ') arg++;
    if (*arg) { *arg++ = 0; while (*arg == ' ') arg++; }
    #define IS(s) (!strcmp_(line, s))
    if (IS("help") || IS("?")) cmd_help();
    else if (IS("info")) cmd_info();
    else if (IS("memory")) cmd_memory();
    else if (IS("storage")) cmd_storage();
    else if (IS("pci")) { pr("PCI devices:\n"); cmd_pci(0, NULL, 0); }
    else if (IS("heaptest")) cmd_heaptest();
    else if (IS("tensortest")) cmd_tensortest();
    else if (IS("avx")) cmd_avx(arg);
    else if (IS("gguf")) cmd_gguf(arg);
    else if (IS("gen")) cmd_gen(arg, 0);
    else if (IS("chat")) cmd_gen(arg, 1);
    else if (IS("cat")) { size_t n; char *d = *arg ? read_file(arg, &n) : NULL; if (d) { con_puts(d); con_puts("\n"); heap_free(d); } else pr("cat: cannot read '%s'\n", arg); }
    else if (IS("reboot")) ST->RuntimeServices->ResetSystem(EfiResetCold, EFI_SUCCESS, 0, NULL);
    else if (IS("shutdown")) ST->RuntimeServices->ResetSystem(EfiResetShutdown, EFI_SUCCESS, 0, NULL);
    else if (IS("models")) cmd_models();
    else if (IS("config")) cmd_config();
    else if (IS("verify")) cmd_verify(arg);
    else if (IS("talk")) cmd_talk(arg);
    else if (IS("menu")) cmd_menu();
    else if (IS("exit")) return 1;
    else pr("Unknown command '%s'. Type 'help'.\n", line);
    return 0;
}

/* Framebuffer console: uses the GOP linear framebuffer (capped to 1280x800 at the top-left so scrolling stays cheap on big screens). */
static void fb_setup(void) {
    EFI_GRAPHICS_OUTPUT_PROTOCOL *gop = NULL;
    if (EFI_ERROR(BS->LocateProtocol(&EFI_GOP_GUID, NULL, (void **)&gop)) || !gop || !gop->Mode || !gop->Mode->Info || !gop->Mode->FrameBufferBase) return;
    EFI_GOP_MODE_INFO *mi = gop->Mode->Info; if (mi->PixelFormat > 1) return;          /* 0 = RGB, 1 = BGR; bitmask/blt-only modes keep the text console */
    uint32_t w = mi->HorizontalResolution < 1280 ? mi->HorizontalResolution : 1280, h = mi->VerticalResolution < 800 ? mi->VerticalResolution : 800;
    EFI_PHYSICAL_ADDRESS a; UINTN bytes = (UINTN)mi->PixelsPerScanLine * mi->VerticalResolution * 4, pg = (bytes + 4095) / 4096;
    if (EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, pg, &a))) return;
    if (fbcon_init((void *)(uintptr_t)gop->Mode->FrameBufferBase, w, h, mi->PixelsPerScanLine, (int)mi->PixelFormat, (void *)(uintptr_t)a)) { BS->FreePages(a, pg); return; }
    g_fb_on = 1;
}

/* ---------------- entry ---------------- */
EFI_STATUS efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE *st) {
    (void)image; ST = st; BS = st->BootServices;
    BS->SetWatchdogTimer(0, 0, 0, NULL);                       /* otherwise firmware reboots after 5 min */
    ST->ConOut->ClearScreen(ST->ConOut);
    fb_setup();

    EFI_PHYSICAL_ADDRESS heap_addr = 0; UINTN pages = HEAP_PAGES_WANT;
    while (pages >= 64 && EFI_ERROR(BS->AllocatePages(AllocateAnyPages, EfiLoaderData, pages, &heap_addr))) pages /= 2;
    if (pages < 64 || heap_init((void *)(uintptr_t)heap_addr, pages * 4096)) { con_puts("FATAL: cannot allocate heap\n"); return EFI_OUT_OF_RESOURCES; }
    log_set_sink(log_to_console);

    cpu_detect(&g_cpu);
    scan_memory();
    cmd_pci(1, g_gpu, sizeof g_gpu);

    banner();
    cmd_info();
    color(EFI_LIGHTGREEN); pr("\nStatus: READY");  color(EFI_LIGHTGRAY);
    pr("   (heap %u MiB)\n", (unsigned)(pages * 4096 >> 20));

    /* Optional scripted run: \POCKETAI\AUTORUN.TXT, one command per line (used for automated QEMU tests). */
    cfg_load();
    if (cfg_wants_avx()) cmd_avx("on");
    size_t alen; char *auto_txt = read_file("\\POCKETAI\\AUTORUN.TXT", &alen);
    if (auto_txt) {
        LOGI("AUTORUN.TXT found (%u bytes)", (unsigned)alen);
        g_script_p = auto_txt; g_script_on = 1;                 /* talk/menu read their input lines from the script too */
        while (*g_script_p) {
            char *p = g_script_p, *e = p; while (*e && *e != '\n' && *e != '\r') e++;
            char saved = *e; *e = 0; g_script_p = saved ? e + 1 : e;
            if (*p && *p != '#') { pr("\npocketai> %s\n", p); if (run_command(p)) { g_script_on = 0; heap_free(auto_txt); pr("AUTORUN done: exit\n"); return EFI_SUCCESS; } }
        }
        g_script_on = 0; heap_free(auto_txt); pr("AUTORUN done\n");
    } else if (config_get(&g_cfg, "autostart", "menu")[0] == 'm') cmd_menu();

    pr("\nType 'help' for commands.\n");
    char line[128];
    for (;;) {
        color(EFI_YELLOW); pr("pocketai> "); color(EFI_LIGHTGRAY);
        if (!readline(line, sizeof line)) continue;
        if (run_command(line)) break;
    }
    pr("Bye.\n");
    return EFI_SUCCESS;
}
