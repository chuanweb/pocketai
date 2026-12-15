POCKETAI - portable AI on a USB stick
=====================================
1. Plug in a USB stick formatted as FAT32 (a normal new stick usually is).
2. Double-click INSTALL_TO_USB.bat, pick the USB drive letter, type YES. It only copies files; nothing is formatted or deleted.
3. Double-click ADD_MODEL.bat to put a model on the USB:
   1 = you already have a .gguf file (drag it into the window to paste its path), it is copied for you;
   2 = Gemma 4 E2B (3.5 GB, needs a PC with 8 GB RAM or more): the script runs  ollama pull gemma4:e2b  for you
       (install Ollama first from https://ollama.com/download) and copies the right file onto the USB.
   Doing it by hand also works: copy any .gguf into <USB>:\POCKETAI\MODELS (a model without a hash entry still loads).
   Limits: the USB must be FAT32, so one file must be smaller than 4 GB. Small models need ~1 GB of RAM.
   Only models that PocketAI supports will run: tested are SmolLM2-135M-Instruct (Q8_0) and Gemma 4 E2B as pulled by Ollama.
4. Boot the PC from the USB (boot menu key F12 / F10 / Esc / F8) with Secure Boot turned off. PocketAI starts and shows a menu.
   Vietnamese: type Telex (tieengs Vieetj = tieng Viet with marks). /telex off turns it off.
Settings: <USB>:\POCKETAI\CONFIG\POCKETAI.CFG
Model licences belong to their authors and are not included.
