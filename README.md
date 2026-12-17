<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/key-recovery-dark.svg" />
  <img src="assets/key-recovery-light.svg" width="100%" alt="Sixteen cells, one per byte of an AES-128 round key. Each shows the best guess of a side-channel attack and settles on the right value as the number of traces grows to 20,000." />
</picture>

A replay of my [side-channel attack](https://github.com/ElMonstroDelBrest/Secu_Comp)
on an AES-128 running on an FPGA. Every frame is computed from the real
traces: nothing is simulated.

I'm a third-year engineering student at ENSTA Bretagne, in the digital
systems design track (CSN, Conception de systèmes numériques).

Most of what I build sits between hardware and machine learning: models
that run on the machine in front of you, attacks on cryptographic
hardware, and self-supervised learning on time series.

- [ChaosAI](https://github.com/ElMonstroDelBrest/ChaosAI) is a
  33M-parameter Mamba-3 JEPA pretrained on 838M tokens of market data.
  With the usual out-of-sample split it scored a Sharpe of 6.57. On data
  from after pretraining it scored −0.45. The repository measures that
  leak and shows that a flow-matching auxiliary loss brings the gap down
  to 0.08
  ([write-up](https://github.com/ElMonstroDelBrest/ChaosAI/blob/main/results/v6.5_cfm_leakage_elimination.md)).
  Written in JAX, trained on TPUs.

- [npuwhisper](https://github.com/ElMonstroDelBrest/npuwhisper) is
  dictation for GNOME on Wayland. Press Super+W, talk, and the text is
  pasted into the focused window. Whisper runs on the Intel Core Ultra NPU
  through OpenVINO, so no audio leaves the machine. Transcription takes
  from about 1.4 s with whisper-large-v3-turbo on a Core Ultra 7 255HX.

- [Secu_Comp](https://github.com/ElMonstroDelBrest/Secu_Comp) is a
  correlation power analysis on electromagnetic traces of an AES-128
  running on an FPGA. All 16 key bytes come out right for the first time
  at about 8,000 of the 20,000 captured traces, and stay right from about
  10,700 on. MATLAB, coursework for the hardware security class.

- [Quantnuis](https://github.com/ElMonstroDelBrest/Quantnuis-Web-Site)
  finds noisy vehicles in audio recordings in two steps: is there a
  vehicle, then how loud is it. TensorFlow models behind a FastAPI
  backend and an Angular front end, deployed on AWS. School project.

I use AI coding assistants, including to write code in languages I
haven't mastered yet. The technologies in a repository are not a list of
what I can write on my own.

[george-daniel.gherasim@ensta.fr](mailto:george-daniel.gherasim@ensta.fr)
