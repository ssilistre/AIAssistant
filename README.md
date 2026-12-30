# AIAssistant

AIAssistant draws red boxes around faces in a webcam feed and prints scene descriptions in the terminal. Ask **“Ne görüyorsun?”** in Turkish to see the latest description again.

[Run the demo](#run-the-demo) · [Turkish voice commands](#turkish-voice-commands)

## Run the demo

You'll need Python 3, a desktop display, a webcam and a microphone. The [SpeechRecognition](https://pypi.org/project/SpeechRecognition/) audio extra installs PyAudio, which may need PortAudio development files on Linux and macOS.

**The microphone starts automatically.** Voice recognition sends recorded speech to Google for Turkish transcription (`tr-TR`) and requires an internet connection. Image captioning runs on the CPU using Salesforce's [BLIP model](https://huggingface.co/Salesforce/blip-image-captioning-large). The first run downloads the model unless it's already cached.

```bash
python -m pip install torch transformers pillow opencv-python "SpeechRecognition[audio]"
python main.py
```

Keep the terminal visible next to the **Camera** window. OpenCV marks faces in the live feed. When you see `Dinleniyor...`, say `ne görüyorsun`. If you ask before BLIP finishes the first caption, you'll see this exchange.

```text
Dinleniyor...
Algılanan: ne görüyorsun
İlk açıklama bekleniyor.
```

Watch for a line starting with `Caption:`. The next time you ask, the assistant prints that stored description. The [caption loop](main.py) waits five seconds between passes, so the description can lag behind the video.

**To quit, press `q` in the Camera window.** The spoken quit command only stops the microphone listener.

## Turkish voice commands

All replies appear in the terminal. The listener checks for these phrases in the recognized text.

| Say | What happens |
| --- | --- |
| `ne görüyorsun` | Prints the latest caption, or `İlk açıklama bekleniyor.` while waiting for the first one. |
| `merhaba` | Prints `Merhaba, nasıl yardımcı olabilirim?` |
| `kamera durumu` | Always prints `Kamera şu anda aktif.` without checking the camera. |
| `yardım et` | Lists four commands, omitting `chrome aç` and `ne görüyorsun`. |
| `chrome aç` | Prints `Chrome başlatılıyor...` without launching a browser. |
| `programı kapat` | Stops voice input. The camera and caption loop keep running. |

**If voice input stops**, the listener may have timed out. It waits up to five seconds for speech to start and records up to five seconds per phrase. An uncaught start timeout ends the listening thread. Press `q` in **Camera** and run `python main.py` again to restart it.

## License

[GNU General Public License v3.0](LICENSE)
