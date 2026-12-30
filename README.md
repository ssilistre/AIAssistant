# AIAssistant

AIAssistant uses OpenCV to draw red boxes around faces in a live webcam feed. Salesforce's [BLIP model](https://huggingface.co/Salesforce/blip-image-captioning-large) runs on the CPU and periodically prints a description of the scene in the terminal.

## Run

You'll need Python 3, a desktop display, a webcam and a microphone. The [SpeechRecognition](https://pypi.org/project/SpeechRecognition/) audio extra installs PyAudio, which may require PortAudio development files on Linux and macOS.

The first run downloads the model unless it's already cached. **Voice recognition sends recorded audio to Google for Turkish transcription (`tr-TR`) and requires an internet connection.**

```bash
python -m pip install torch transformers pillow opencv-python "SpeechRecognition[audio]"
python main.py
```

Press **q** in the **Camera** window to quit.

## Turkish voice commands

| Phrase | What happens |
| --- | --- |
| `ne görüyorsun` | Prints the latest caption or a message while waiting for the first one. |
| `merhaba` | Prints a greeting. |
| `kamera durumu` | Always says the camera is active, without checking it. |
| `yardım et` | Prints a partial list of commands. |
| `chrome aç` | Prints a message without launching Chrome. |
| `programı kapat` | Stops voice input. The camera window stays open. |

Voice input can also stop if no speech starts within five seconds.

## License

[GNU General Public License v3.0](LICENSE)
