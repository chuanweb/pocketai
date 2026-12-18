# PocketAI: AI chạy từ USB, không cần hệ điều hành

**Cắm USB, khởi động máy từ USB và trò chuyện với một model ngôn ngữ chạy ngay trên máy. Không cần Windows, không cần Linux, không cần cài đặt, không cần internet.**

PocketAI là ứng dụng UEFI viết bằng C thuần (không libc, không hệ điều hành). Nó đọc model GGUF từ USB và tự chạy toàn bộ phép tính transformer, có kernel AVX2, bộ tách từ, console khung hình và bộ gõ tiếng Việt Telex.

> [English](README.md) | Tiếng Việt

**Trạng thái: thử nghiệm. Đã chạy được trên 1 máy thật (boot từ USB, hiện chữ Việt, trò chuyện với Gemma 4 E2B khoảng 2 token/giây); phần còn lại mới kiểm tra trong QEMU. Cần thêm báo cáo từ các máy thật khác.**

## Đã làm được

- Chạy model thật: **SmolLM2-135M-Instruct** (138 MB) và **Gemma 4 E2B** (3,5 GB). Kết quả tính toán khớp PyTorch (Gemma 4: 16/16 vị trí).
- Kernel AVX2 tự bật khi CPU hỗ trợ. Đã đo: SmolLM2 khoảng 95 token/giây trên một lõi i7-13700T (chạy trực tiếp, không giả lập); Gemma 4 khoảng 1,4-1,9 token/giây trong QEMU. Trên máy thật (i7-13700T, để bàn) Gemma 4 đạt khoảng 2,1 token/giây. Chưa đo trên máy khác.
- Hiển thị đủ chữ Việt bằng font nhúng sẵn, gõ **Telex** trực tiếp (`tieengs Vieetj` ra "tiếng Việt").
- Cài USB bằng một cú bấm (`INSTALL_TO_USB.bat`), thêm model bằng `ADD_MODEL.bat`. Không format, không xoá gì.
- Chưa có: hình ảnh/âm thanh, GPU, đa nhân, AVX-512. **Máy thật: mới kiểm chứng trên 1 máy** (Fujitsu để bàn, i7-13700T, RAM 32 GB, tắt Secure Boot, ngữ cảnh 512 token).

## Dùng thử (không cần biên dịch)

1. Tải `PocketAI-USB.zip` ở mục [Releases](https://github.com/chuanweb/pocketai/releases).
2. **USB mới hoặc chưa format? Bấm đúp `SETUP_NEW_USB.bat`: nó xoá sạch USB bạn chọn (phải gõ `ERASE`), format FAT32, cài PocketAI và hỏi có tải Gemma 4 luôn không; xong nhảy tới bước 4.** Nếu USB đã là FAT32 thì cắm USB, giải nén, bấm đúp `INSTALL_TO_USB.bat`, chọn đúng chữ ổ, gõ `YES`.
3. Bấm đúp `ADD_GEMMA4.bat` để tải Gemma 4 E2B thẳng vào USB (hỏi `YES` trước, tải tiếp được nếu bị ngắt, tự kiểm SHA-256, không cần Ollama), hoặc `ADD_MODEL.bat` để chép file `.gguf` bạn có sẵn. Mỗi file phải dưới 4 GB. Model không kèm theo và có giấy phép riêng.
4. Khởi động máy từ USB (phím F12/F10/Esc/F8), cần UEFI x86-64 và **tắt Secure Boot**. Gemma 4 cần RAM từ 8 GB; SmolLM2 cần khoảng 1 GB.
5. Chọn model trong menu hoặc gõ `talk`. Lệnh: `/reset`, `/exit`, `/telex on|off`.

## Cần giúp: thử trên máy thật

Hãy khởi động thử trên máy thật rồi [mở báo cáo phần cứng](../../issues/new?template=hardware_report.md): hãng máy, CPU, RAM, có boot không, chữ Việt và Telex có đúng không, tốc độ (`tok/s`).

## Dành cho người phát triển

Xem phần "Build from source" và "Layout" trong [README.md](README.md), cùng `docs/` và `CONTRIBUTING.md`. Mã nguồn dùng giấy phép MIT.
