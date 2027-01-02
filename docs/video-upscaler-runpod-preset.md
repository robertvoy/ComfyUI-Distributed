![Clipboard Image](https://github.com/user-attachments/assets/5dc5224f-3f47-442c-b94a-116afeb28132)

**Accelerated Creative Video Upscaler On Runpod:**

1. Use the [ComfyUI Distributed Pod](https://get.runpod.io/comfyui-distributed) template (partner link, supports this project).
2. Filter instances by CUDA 13.0 or newer (add filter in Additional Filters at the top of the page).
3. Choose 4x 5090s
4. Press Edit Template to configure the pod's Environment Variables:
	- CIVITAI_API_TOKEN: Not necessary for this workflow.
	- HF_API_TOKEN: [get your token here](https://huggingface.co/settings/tokens)
	- PRESET_VIDEO_UPSCALER: set to true. This will download everything you need.
5. Deploy your pod.
6. Once pod setup is complete, connect to ComfyUI running on your pod.
7. In ComfyUI, open the **Distributed** panel on the left. There's a worker for each extra GPU.
8. Approve the workers. They can't launch until you do:
	1. Expand **Review worker permissions**, check the list and click **Copy JSON**.
	2. Open JupyterLab from the Pod's **Connect** menu, then open a **Terminal** and run:
		```bash
		mkdir -p ~/.config/comfyui-distributed
		cat > ~/.config/comfyui-distributed/workers.json
		```
	3. Paste the JSON, press **Enter**, then **Ctrl+D** to save it.
	4. Back in ComfyUI, click **Refresh permissions**. Workers no longer say **Needs approval**.

	Stopping the Pod deletes this file, so repeat this step when you start it again. [More about worker permissions](worker-permissions.md).
9. Launch the workers.
10. [Load the workflow.](https://github.com/robertvoy/ComfyUI-Distributed/blob/main/workflows/distributed-upscale-video.json)
11. Upload video, add prompt and run workflow.
12. Right-click the Video Combine node and click Save Preview to save the video.
