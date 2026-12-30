# Copyright 2025 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import multiprocessing as mp
import torch
import os
from functools import partial
import gradio as gr
import traceback
from tts.infer_cli import MegaTTS3DiTInfer, convert_to_wav, cut_wav


LOCAL_SERVER_NAMES = {'127.0.0.1', 'localhost', '::1'}


def model_worker(input_queue, output_queue, device_id):
    device = None
    if device_id is not None:
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{device_id}')
        else:
            # Forcing CUDA on a CPU-only torch build would kill the worker
            # during model construction (issue #97); fall back to CPU.
            print(f"| Warning: CUDA_VISIBLE_DEVICES requested cuda:{device_id} but CUDA is not available; falling back to CPU.")
            device = torch.device('cpu')
    infer_pipe = MegaTTS3DiTInfer(device=device)

    while True:
        task = input_queue.get()
        inp_audio_path, inp_npy_path, inp_text, infer_timestep, p_w, t_w = task
        try:
            convert_to_wav(inp_audio_path)
            wav_path = os.path.splitext(inp_audio_path)[0] + '.wav'
            cut_wav(wav_path, max_len=28)
            with open(wav_path, 'rb') as file:
                file_content = file.read()
            resource_context = infer_pipe.preprocess(file_content, latent_file=inp_npy_path)
            wav_bytes = infer_pipe.forward(resource_context, inp_text, time_step=infer_timestep, p_w=p_w, t_w=t_w)
            output_queue.put(wav_bytes)
        except Exception as e:
            traceback.print_exc()
            print(task, str(e))
            output_queue.put(None)


def main(inp_audio, inp_npy, inp_text, infer_timestep, p_w, t_w, processes, input_queue, output_queue):
    print("Push task to the inp queue |", inp_audio, inp_npy, inp_text, infer_timestep, p_w, t_w)
    input_queue.put((inp_audio, inp_npy, inp_text, infer_timestep, p_w, t_w))
    res = output_queue.get()
    if res is not None:
        return res
    else:
        print("")
        return None


def build_gradio_launch_kwargs():
    # Gradio's launch() self-check issues an HTTP request to the local
    # server via httpx; if HTTP(S)_PROXY is set without NO_PROXY covering
    # loopback, that request goes through the proxy and fails with
    # "connection refused" even though the server started (issue #129).
    os.environ.setdefault('NO_PROXY', '127.0.0.1,localhost,::1')
    os.environ.setdefault('no_proxy', '127.0.0.1,localhost,::1')
    server_name = os.environ.get('GRADIO_SERVER_NAME', '127.0.0.1')
    server_port = int(os.environ.get('GRADIO_SERVER_PORT', '7860'))
    username = os.environ.get('GRADIO_USERNAME')
    password = os.environ.get('GRADIO_PASSWORD')

    if bool(username) != bool(password):
        raise RuntimeError('GRADIO_USERNAME and GRADIO_PASSWORD must be set together.')

    auth = (username, password) if username and password else None
    if server_name not in LOCAL_SERVER_NAMES and auth is None:
        raise RuntimeError(
            'Refusing to expose Gradio on a non-local host without auth. '
            'Set GRADIO_USERNAME and GRADIO_PASSWORD, or keep '
            'GRADIO_SERVER_NAME=127.0.0.1.'
        )

    return {
        'auth': auth,
        'debug': False,
        'enable_monitoring': False,
        'server_name': server_name,
        'server_port': server_port,
    }


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    mp_manager = mp.Manager()

    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if devices not in ('', '-1'):
        devices = devices.split(",")
    else:
        # '' = unset (auto-detect in workers); '-1' = GPUs disabled.
        devices = None
    
    num_workers = 1
    input_queue = mp_manager.Queue()
    output_queue = mp_manager.Queue()
    processes = []

    print("Start open workers")
    for i in range(num_workers):
        p = mp.Process(target=model_worker, args=(input_queue, output_queue, i % len(devices) if devices is not None else None))
        p.start()
        processes.append(p)

    api_interface = gr.Interface(fn=
                                partial(main, processes=processes, input_queue=input_queue, 
                                        output_queue=output_queue), 
                                inputs=[gr.Audio(type="filepath", label="Upload .wav"), gr.File(type="filepath", label="Upload .npy"), "text", 
                                        gr.Number(label="infer timestep", value=32),
                                        gr.Number(label="Intelligibility Weight", value=1.4),
                                        gr.Number(label="Similarity Weight", value=3.0)], outputs=[gr.Audio(label="Synthesized Audio")],
                                title="MegaTTS3",  
                                description="Upload a speech clip as a reference for timbre, " +
                                "upload the pre-extracted latent file, "+
                                "input the target text, and receive the cloned voice.", concurrency_limit=1)
    api_interface.launch(**build_gradio_launch_kwargs())
    for p in processes:
        p.join()
