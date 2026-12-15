POCKETAI - portable AI on a USB stick
=====================================
0. NEW or unformatted USB stick (or one that is not FAT32)? Just double-click SETUP_NEW_USB.bat: it does everything
   (erase -> FAT32 -> install -> optional Gemma 4 download). It ERASES the stick you pick and makes you type ERASE first;
   it only offers USB sticks up to 128 GB and never the Windows disk. Then skip to step 4.
1. Otherwise plug in a USB stick formatted as FAT32 (a normal new stick usually is).
2. Double-click INSTALL_TO_USB.bat, pick the USB drive letter, type YES. It only copies files; nothing is formatted or deleted.
3. Double-click ADD_MODEL.bat to put a model on the USB:
   1 = you already have a .gguf file (drag it into the window to paste its path), it is copied for you;
   2 = Gemma 4 E2B (3.5 GB, needs a PC with 8 GB RAM or more): downloads it straight onto the USB after you type YES
       (internet needed; resumes if interrupted; checked against a SHA-256). Shortcut: just double-click ADD_GEMMA4.bat.
   3 = copy Gemma 4 E2B that Ollama already has on this PC.
   Doing it by hand also works: copy any .gguf into <USB>:\POCKETAI\MODELS (a model without a hash entry still loads).
   Limits: the USB must be FAT32, so one file must be smaller than 4 GB. Small models need ~1 GB of RAM.
   Only models that PocketAI supports will run: tested are SmolLM2-135M-Instruct (Q8_0) and Gemma 4 E2B as pulled by Ollama.
4. Boot the PC from the USB (boot menu key F12 / F10 / Esc / F8) with Secure Boot turned off. PocketAI starts and shows a menu.
   Vietnamese: type Telex (tieengs Vieetj = tieng Viet with marks). /telex off turns it off.
Settings: <USB>:\POCKETAI\CONFIG\POCKETAI.CFG
Model licences belong to their authors and are not included.
