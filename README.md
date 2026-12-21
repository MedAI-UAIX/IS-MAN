# IS-MAN

![IS-MAN System Overview](demo/IS-MAN.jpg)

This repository contains three components of the IS-MAN ultrasound research project. Each has its own setup instructions.

| Component | Contents |
| --- | --- |
| [SonoPilot](SonoPilot/README.md) | Ultrasound segmentation, thyroid nodule detection and anatomical keypoint localization |
| [SonoMind](SonoMind/README.md) | Multi-agent workflow and user interface |
| [Franka_ws](Franka_ws/README.md) | Independent ROS workspace for Franka robots |
| [demo](demo/) | Example images and project illustrations |

## Image inference

Install the dependencies from the repository root.

```bash
python -m pip install -r SonoPilot/requirements.txt
```

See the [segmentation](SonoPilot/Segmentation/README.md), [detection](SonoPilot/LesionDetection/README.md) and [keypoint](SonoPilot/KeypointDetection/README.md) guides for weight file paths. Run each script from its own directory.

## SonoMind

Follow the [SonoMind setup guide](SonoMind/README.md#quickstart) to configure the models and start the UI. The sonographer starts in simulation mode.

## Scope of Release

This repository provides selected components of the IS-MAN research
system for academic research, methodological understanding, and
demonstration purposes.

Due to intellectual property and patent-related considerations,
certain components have been simplified or replaced with simulated
implementations for demonstration purposes. Simulated feedback is intended solely to illustrate the agent
workflow and does not represent actual clinical detection results.

For academic collaboration or requests for access to additional
implementations, please contact the corresponding author.

## License

Unless otherwise specified, the original code developed for this project
is licensed under the [Apache License 2.0](LICENSE).

Third-party components retain their respective copyrights and licenses.

## 🔗 Dependencies and Acknowledgements

This project builds upon several open-source projects and pretrained models. We gratefully acknowledge the following repositories and frameworks:

- **libfranka** for low-level robotic control
  https://github.com/frankaemika/libfranka
- **Qwen3 Models** for LLM-based agents in SonoMind
  https://huggingface.co/Qwen
- **LLaMA-Factory** for model deployment and fine-tuning
  https://github.com/hiyouga/LLaMA-Factory/tree/main
- **LangChain** for agent orchestration
  https://github.com/langchain-ai/langchain
- **Ultralytics YOLO** for detection and keypoint models
  https://github.com/ultralytics/ultralytics
- **PubMedBERT** for medical text embeddings
  https://huggingface.co/NeuML/pubmedbert-base-embeddings

All code and models are used under their respective licenses. Please refer to their original repositories for license details.
