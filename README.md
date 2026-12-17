### Machine learning, from pretraining on TPUs to inference on a laptop NPU.

I'm a third-year engineering student at ENSTA Bretagne. My field is
machine learning: self-supervised models for time series, speech and
audio, and on-device inference.

**[ChaosAI](https://github.com/ElMonstroDelBrest/ChaosAI)** · self-supervised world model for time series<br />
A 33M-parameter Mamba-3 JEPA pretrained on 838M tokens of market data.
With the usual out-of-sample split it scored a Sharpe of 6.57. On data
from after pretraining it scored −0.45. The repository measures that leak
and shows that a flow-matching auxiliary loss brings the gap down to 0.08
([write-up](https://github.com/ElMonstroDelBrest/ChaosAI/blob/main/results/v6.5_cfm_leakage_elimination.md)).
Written in JAX, trained on TPUs.

**[npuwhisper](https://github.com/ElMonstroDelBrest/npuwhisper)** · on-device speech recognition<br />
Dictation for GNOME on Wayland: press Super+W, talk, and the text is
pasted into the focused window. Whisper runs on the Intel Core Ultra NPU
through OpenVINO, so no audio leaves the machine. Transcription takes
from about 1.4 s with whisper-large-v3-turbo on a Core Ultra 7 255HX.

**[Quantnuis](https://github.com/ElMonstroDelBrest/Quantnuis-Web-Site)** · audio classification<br />
Finds noisy vehicles in audio recordings in two steps: is there a
vehicle, then how loud is it. TensorFlow models behind a FastAPI backend
and an Angular front end, deployed on AWS.

I use AI coding assistants, including to write code in languages I
haven't mastered yet. The technologies in a repository are not a list of
what I can write on my own.

[george-daniel.gherasim@ensta.fr](mailto:george-daniel.gherasim@ensta.fr)
