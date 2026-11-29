# Eyes4AI Text Repair for ComfyUI

Check and repair spelling in photos and AI-generated images. Gemini identifies misspelled words and nearby lettering in the same style. Your image editor proposes the repair. A second Gemini check reads the edited text and compares the lettering with the source before the workflow saves it.

| Start here | What it does |
| --- | --- |
| [Check text only](examples/check-text-only.json) | Upload an image and see the proposed spelling fixes. This graph uses Gemini and runs without an image-edit model. |
| [SenseNova U1.6 automatic repair](examples/sensenova-u1-6-text-repair.json) | Upload an image and run the full SenseNova example. It repairs localized crops and saves the reviewed result. |

## Install

Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI. The package uses Requests, PyTorch, and Pillow from a standard ComfyUI installation. If Requests is missing, install `requirements.txt` using the same Python environment as ComfyUI.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bewizsky/eyes4ai-text-repair.git
```

If you installed the earlier standalone `eyes4ai_hosted_text_repair` folder, move it out of `custom_nodes` before installing this package. Both versions use the same node IDs so existing graphs can load. The Eyes4AI Kaggle notebook already bundles the earlier version in its own session.

## Set up Gemini

1. Create a key for a free-tier project in [Google AI Studio](https://aistudio.google.com/apikey).
2. Set `GEMINI_API_KEY` in the environment that launches ComfyUI, then restart the process. In Kaggle use **Add-ons → Secrets** and grant the notebook access.
3. Run a workflow. Add **Preview Any** to the planner's `repair_report` output to display proposed fixes. Use the review node's report to see what actually passed.

The nodes use Gemini 3.1 Flash-Lite. The analysis call sends a resized copy of the input image to Google. The review call sends before-and-after crops when there are repairs to verify. Free API access depends on region and quota, and Google may use free-tier inputs to improve its services. [Gemini API keys](https://ai.google.dev/gemini-api/docs/api-key) · [Pricing and free-tier data use](https://ai.google.dev/gemini-api/docs/pricing)

## Use the nodes with your own image editor

Find the three nodes under **Eyes4AI → Text repair**.

| Node | How to wire it |
| --- | --- |
| **Gemini Lettering Analysis and Repair Plan** | Connect your source `IMAGE`. Send `style_reference_crops` to the editor's source image input and `edit_instruction` to its prompt. For masked editors, send `edit_masks` to the mask input. White marks the editable region. |
| **Blend Lettering Into the Original** | Connect the source image to `original`, the editor's decoded images to `edited`, and the planner's `needs_edit` and `repair_regions` to the matching inputs. |
| **Gemini Spelling and Style Review** | Connect the original image, the blend output as `candidate`, and the planner's `repair_regions`. Connect `image` to **Save Image** and `repair_report` to **Preview Any**. |

The planner can emit several prompt, image, and mask pairs. Use an editor graph that processes one crop per prompt, keeps the framing, and returns one image per crop in the same order. Set its latent or image batch size to **1**. If the prompt widget has no socket, convert it to an input. Where the editor needs width and height, derive those from the reference crop. The blend resizes the decoded crop back to its original dimensions and pastes only the target regions. The review keeps original pixels where spelling or visual matching fails.

## Run the SenseNova example

1. Use ComfyUI with native SenseNova U1.6 support. The example was checked against the ComfyUI build used by the Eyes4AI notebook.
2. Download the two files from [Comfy-Org/SenseNova-U1 on Hugging Face](https://huggingface.co/Comfy-Org/SenseNova-U1) and place them under the corresponding model folders.

   | File | Folder |
   | --- | --- |
   | `sensenova_u1.6_8b_mot_int8_convrot.safetensors` | `ComfyUI/models/checkpoints/` |
   | `sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors` | `ComfyUI/models/loras/` |

3. Import the [example workflow](examples/sensenova-u1-6-text-repair.json), upload one broken-text image, and click **Run**. The weights total 18.44 GB before runtime files and outputs. You can also start with the [Eyes4AI Kaggle notebook](https://www.kaggle.com/code/eyeforai/sensenova-u1-6-automatic-text-repair).

The check-only and full repair graphs were tested with simulated Gemini responses and a local ComfyUI CPU editor substitute. Visual results depend on the selected image editor and input. Live Gemini, SenseNova on Kaggle T4, and other image models have not been verified for this standalone release.

The SenseNova example adapts the [Comfy Org image-edit template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_sensenova_u16_image_edit.json). Its original [MIT notice](licenses/Comfy-Org-workflow-templates-MIT.txt) is included.
