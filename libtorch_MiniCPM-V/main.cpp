#include <torch/torch.h>
#include "c10\cuda\CUDAFunctions.h"
#include <torch/nn/modules/conv.h>

#pragma comment(lib, "ws2_32.lib")

#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#include <stdio.h>
#include <windows.h>
#include <assert.h>

int LoadPretrainedWeights(const char* filename, void* parameter_buffer, int size);
int LoadPretrainedWeightsToGPU(const char* filename, void* parameter_buffer, int size, torch::Dtype);
int LoadPretrainedWeightsEx(const char* filename, torch::Tensor& param);
void SpinForEver(const char* pszMessage);
int Compare(torch::Tensor x, const char* gtFile, float epsilon);
int Compare(float* test_data, float* gt_data, int len, float epsilon);
int WriteDataToFile(const char* file_name, void* data, size_t data_size);
void DisplayImage99(float* pdblImage, int iHeight, int iWidth, char* pszWindowName, int iChannels, int iWaitTime);
void what_where(torch::Tensor);
int load_video(const char* video_path, float** pch_buff, int* fr_cnt, int* ht, int* wt);
void get_patch(int patch_index, float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer);
void generate_patches(float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer);
int summarize(char* raw_response, char* summary, uint32_t summary_buffer_size);


/*
const torch::Device device_a(torch::kCUDA, 0);
const torch::Device device_b(torch::kCPU, 0);
const torch::Device device_c(torch::kCUDA, 2);

const torch::Dtype dtype_a(torch::kHalf);
const torch::Dtype dtype_b(torch::kFloat);
const torch::Dtype dtype_c(torch::kHalf);
*/


const torch::Device device_a(torch::kCUDA, 2);
const torch::Device device_b(torch::kCUDA, 1);
const torch::Device device_c(torch::kCUDA, 0);

const torch::Dtype dtype_a(torch::kHalf);
const torch::Dtype dtype_b(torch::kHalf);
const torch::Dtype dtype_c(torch::kHalf);


/*
const torch::Device device_a(torch::kCPU, 0);
const torch::Device device_b(torch::kCPU, 0);
const torch::Device device_c(torch::kCPU, 0);

const torch::Dtype dtype_a(torch::kFloat);
const torch::Dtype dtype_b(torch::kFloat);
const torch::Dtype dtype_c(torch::kFloat);
*/

#include "resampler.h"
#include "vpm.h"
#include "llama.h"
#include "python_tokenizer.h"

//torch::DeviceType device_type = torch::kCUDA;
//torch::DeviceType device_type = torch::kCPU;
//torch::Device device(device_type, 0);


class MiniCPM_V : public torch::nn::Cloneable<MiniCPM_V>
{
public:
	MiniCPM_V(const char* tokenizer_path)
	{
		int num_layers = 27;
		int max_size = 70;
		int num_llm_layers = 32;

		tokenizer_ = InitializePythonTokenizer("openbmb/MiniCPM-Llama3-V-2_5", 1024);
		int vocab_size = GetPythonTokenizerVocabularySize(tokenizer_);

		vpm_ = register_module<vpm>("vpm", std::make_shared <vpm>(num_layers, device_a, dtype_a));
		resampler_ = register_module<resampler>("resampler", std::make_shared <resampler>(max_size, device_a, dtype_a));
		llm_ = register_module<LLaMA>("llm", std::make_shared <LLaMA>(num_llm_layers, 4096, 128256, 32, 128, 14336, 8, 0, device_c, dtype_c)); // 128256 = vocab size + special tokens
	}

	~MiniCPM_V() {}

	void reset() {};

	torch::Tensor forward(torch::Tensor x, char* prompt)
	{
		torch::Tensor logits;
		return logits;
	}

	void to(const torch::Device device, bool non_blocking = false)
	{
		vpm_->to(device);
		resampler_->to(device);
		llm_->to(torch::Device(torch::kCPU, 0));
	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		vpm_->to(dtype);
		resampler_->to(dtype);
		llm_->to(torch::Device(torch::kCPU, 0));
	}

	void train(bool on)
	{
		//vpm_->train(on);
		//resampler_->train(on);
		llm_->train(on);
	}


#define DO_IT_ALL

	int generate(const char* filename, char* prompt, char* output, unsigned int* output_len)
	{
		torch::NoGradGuard no_grad;
		torch::Tensor images;
		torch::Tensor x;
		torch::Tensor tgt_sizes;
		torch::Tensor patch_attn_mask;
		unsigned int tokens[1024];
		unsigned int token_buffer_len;

		int max_patches;
		//----------------------------------------------------------------------------------------------------
		// Fake set up
		//all_pixel_values = torch.nn.utils.rnn.pad_sequence(all_pixel_values, batch_first = True, padding_value = 0.0) // pad all images with zero to equalize len
		//all_pixel_values = all_pixel_values.permute(0, 2, 1).reshape(B, 3, -1, L)

		int ret;
		int num_frames;
		int height;
		int width;
		float* patch_buffer;
		int64_t dims[4];
		
		ret = load_video(filename, &patch_buffer, &num_frames, &height, &width);
		if (ret)
		{
			strcpy_s(output, *output_len, "Error: unable to load video file.");
			return ret;
		}

		dims[0] = num_frames;
		dims[1] = 3;
		dims[2] = 14;
		dims[3] = (height * width) / 14; //{ num_frames, 3, 14, (height * width) / 14 };

		torch::ArrayRef<int64_t> image_dims(dims, 4);
		images = torch::from_blob(patch_buffer, image_dims);
		
		
		//num_frames = 18;
		//images = torch::empty({ num_frames, 3, 14, 14448 }); // just sayin, 24 * 43 * 14 = 14448
		//ret = LoadPretrainedWeights("input.bin", images.contiguous().data_ptr(), images.numel() * sizeof(float));
		

		images = images.to(device_a, dtype_a);


		tgt_sizes = torch::empty({ num_frames, 2 }, torch::kInt);

		for (int i = 0; i < num_frames; i++)
		{
			tgt_sizes[i][0] = height / 14;
			tgt_sizes[i][1] = width / 14;
			//tgt_sizes[i][0] = 24;
			//tgt_sizes[i][1] = 43;
		}
		//std::cout << tgt_sizes << "\n";

		max_patches = (height / 14) * (width / 14); // get this by looping through tgt_sizes, then max of all the hights * max of all the widths (*Note*: important when not a video and images may have different dims_
		//max_patches = 24 * 43; // get this by looping through tgt_sizes, then max of all the hights * max of all the widths (*Note*: important when not a video and images may have different dims_

		patch_attn_mask = torch::ones({ num_frames, 1, max_patches }, torch::kBool); // *Note*: everthing is true since all images have the same dims and therefore no padding
		//----------------------------------------------------------------------------------------------------

		/*
		try
		{
			patch_attn_mask = patch_attn_mask.to(device);
		}
		catch (std::exception& e)
		{
			std::cout << e.what() << '\n';
		}
		*/
		patch_attn_mask = patch_attn_mask.to(images.device());
		tgt_sizes = tgt_sizes.to(images.device());

		patch_attn_mask = patch_attn_mask.to(images.dtype());
		tgt_sizes = tgt_sizes.to(images.dtype());



#ifdef DO_IT_ALL
		x = vpm_->forward(images, patch_attn_mask, tgt_sizes);
		//ret = Compare(x, "d:\\xfer\\minicpm-v_wts\\vpm_ouput.bin", 0.005f);

		x = resampler_->forward(x, tgt_sizes);
		//ret = Compare(x, "d:\\xfer\\minicpm-v_wts\\resampler_output.bin", 0.005f);

		//x = x.to(device_b, dtype_b);  // TODO: device fix
		x = x.to(torch::kCPU, torch::kFloat);  // TODO: device fix
#else
		//x = vpm_->forward(images, patch_attn_mask, tgt_sizes);
		//ret = Compare(x, "f:\\shared\\minicpm-v_wts\\vpm_ouput.bin", 0.005f);


		//x = torch::empty({ 18, 1032,  1152 });
		//ret = LoadPretrainedWeights("vpm_ouput.bin", x.contiguous().data_ptr(), x.numel() * sizeof(float));
		//x = resampler_->forward(x, tgt_sizes);
		//std::cout << x.sizes() << "\n";

		//ret = Compare(x, "f:\\shared\\minicpm-v_wts\\resampler_output.bin", 0.0);
		//WriteDataToFile("e:\\shared\\resampler_output.bin", x.contiguous().data_ptr(), x.numel() * sizeof(float));
		x = torch::empty({ 18, 96,  4096 });
		ret = LoadPretrainedWeights("resampler_output.bin", x.contiguous().data_ptr(), x.numel() * sizeof(float));
		x = x.to(torch::kFloat);
		//x = x.to(torch::Device(torch::kCUDA, 0));  // TODO: device fix
		x = x.to(torch::Device(torch::kCPU, 0));  // TODO: device fix
#endif





		//<|begin_of_text|><|start_header_id|>user<|end_header_id|>
		//<image><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk></image>
		//<image><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk></image>
		//<image><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk></image>
		// .
		// .
		// .
		//<image><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk></image>	
		//User prompt goes here.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

		//128000, 128006, 882, 128007, 271, 
		//128010, 128002, 128002, 128002, 128002, 128002 ..... 128002, 128011, 198
		//128010, 128002, 128002, 128002, 128002, 128002 ..... 128002, 128011, 198
		//128010, 128002, 128002, 128002, 128002, 128002 ..... 128002, 128011, 198
		// .
		// .
		// .
		//128010, 128002, 128002, 128002, 128002, 128002 ..... 128002, 128011, 198	
		//xxx, xxx, xxx, xxx, 128009, 128006, 78191, 128007, 271


		//int64_t prompt_head[5] = { 128000, 128006, 882, 128007, 271 };
		//int64_t prompt_tail[5] = { 128009, 128006, 78191, 128007, 271 };
		//int64_t user_prompt[7] = { 3923, 374, 12765, 304, 279, 2835, 30 };

		token_buffer_len = sizeof(tokens) / sizeof(unsigned int);
		ret = PythonTokenizerEncode(tokenizer_, prompt, tokens, &token_buffer_len);

		torch::Tensor prompt_head = torch::tensor({ 128000, 128006, 882, 128007, 271 }, torch::kLong);
		torch::Tensor prompt_middle = torch::empty({ 1 + 96 + 2 }, torch::kLong);
		torch::Tensor prompt_tail = torch::tensor({ 128009, 128006, 78191, 128007, 271 }, torch::kLong);
		//torch::Tensor user_prompt = torch::tensor({ 3923, 374, 12765, 304, 279, 2835, 30 }, torch::kLong); // What is happening in the video?
		//torch::Tensor user_prompt = torch::tensor({ 36227, 264, 2875, 4096, 315, 279, 2835, 13 }, torch::kLong); // Give a short description of the video.
		torch::Tensor user_prompt = torch::from_blob(tokens, { static_cast<long>(token_buffer_len) }, torch::TensorOptions().dtype(torch::kInt)).to(torch::kLong);
		torch::Tensor full_prompt;
		torch::Tensor full_prompt_embedding;

		torch::Tensor resampler_output = x;

		int batch_size = resampler_output.sizes()[0];

		int idx = 0;
		int i;

		prompt_middle[idx++] = 128010;
		for (i = 0; i < 96; i++)
		{
			prompt_middle[idx++] = 128002;
		}
		prompt_middle[idx++] = 128011;
		prompt_middle[idx++] = 198;

		prompt_middle = prompt_middle.repeat({ batch_size });

		uint64_t* view = (uint64_t*)prompt_middle.data_ptr();

		full_prompt = torch::cat({ prompt_head, prompt_middle });
		full_prompt = torch::cat({ full_prompt, user_prompt });
		full_prompt = torch::cat({ full_prompt, prompt_tail });


		full_prompt = full_prompt.to(device_c); // TODO: device fix

		full_prompt_embedding = llm_->embed_tokens(full_prompt);
		full_prompt_embedding = full_prompt_embedding.unsqueeze(0);

		full_prompt = full_prompt.to(torch::kCPU);
		full_prompt_embedding = full_prompt_embedding.to(torch::kCPU, torch::kFloat);

		//
		// now copy [batch_size, 96, 4096] featrues into the 'unk' aka 128002 locations
		//
		idx = 6; // skip header, newline and <image>
		for (i = 0; i < batch_size; i++)
		{
			for (int j = 0; j < 96; j++)
			{
				//for (int k = 0; k < 4096; k++)
				{
					//full_prompt_embedding[0][idx][k] = resampler_output[i][j][k];
					float* fpe;
					float* rso;

					fpe = (float*)full_prompt_embedding.contiguous().data_ptr();
					rso = (float*)resampler_output.contiguous().data_ptr();

					fpe += idx * 4096;
					rso += ((i * 96 * 4096) + (j * 4096));

					memcpy(fpe, rso, sizeof(float) * 4096);
				}
				idx++;
			}

			idx += 3; // skip </image>, newline and <image>
		}
		
		//ret = Compare(full_prompt_embedding, "c:\\xfer\\minicpm-v_wts\\full_prompt_embedding_2.bin", 0.0f);
		//------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
		//WriteDataToFile("c:\\xfer\\minicpm-v_wts\\full_prompt_embedding.bin", full_prompt_embedding.to(torch::kCPU, torch::kFloat).contiguous().data_ptr(), full_prompt_embedding.numel() * sizeof(float));
		/*
		auto temp = torch::zeros_like(full_prompt_embedding).to(torch::kCPU, torch::kFloat);
		LoadPretrainedWeights("full_prompt_embedding.bin", temp.contiguous().data_ptr(), temp.numel() * sizeof(float));
		full_prompt_embedding = temp.to(full_prompt_embedding.device(), full_prompt_embedding.dtype());
		*/
		//------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


		//torch::Tensor test_prompt = torch::tensor({ 128000, 128006, 882, 128007, 271, /**/ 42584, 1047, 264, 2697, /**/ 128009, 128006, 78191, 128007, 271 }, torch::kLong); full_prompt_embedding = llm_->embed_tokens(test_prompt); full_prompt_embedding = full_prompt_embedding.unsqueeze(0);

		std::vector<int> end_conditions = { 128001, 128009 };

		//std::cout << full_prompt_embedding.sizes() << "\n";
		//ret = Compare(full_prompt_embedding, "c:\\xfer\\minicpm-v_wts\\llm_input.bin", 0.005f);

		full_prompt_embedding = full_prompt_embedding.to(device_c, dtype_c); // TODO: device fix


		token_buffer_len = sizeof(tokens) / sizeof(unsigned int);
		llm_->generate(full_prompt_embedding, end_conditions, tokens, &token_buffer_len);


		wchar_t decoded_text[1024];
		unsigned int decoded_text_len = 1024;

		ret = PythonTokenizerDecode(tokenizer_, tokens, token_buffer_len, output, output_len);

		delete[] patch_buffer;

		return 0;
	}

private:
	std::shared_ptr<vpm> vpm_;
	std::shared_ptr<resampler> resampler_;
	std::shared_ptr <LLaMA> llm_;

	void* tokenizer_;

};


int LoadImage();

int fp16test()
{
	struct MLPImpl : torch::nn::Module
	{
		torch::nn::Linear fc1{ nullptr }, fc2{ nullptr };
		MLPImpl()
		{
			fc1 = register_module("fc1", torch::nn::Linear(784, 256));
			fc2 = register_module("fc2", torch::nn::Linear(256, 10));
		}

		torch::Tensor forward(torch::Tensor x)
		{
			x = torch::relu(fc1(x));
			return fc2(x);
		}
	};
	TORCH_MODULE(MLP);


	torch::Device gpu(torch::kCUDA, 0);

	MLP net;

	torch::NoGradGuard guard;
	net->to(gpu);


	try
	{
		auto x = torch::randn({ 1, 784 }, torch::dtype(torch::kFloat).device(gpu));
	}
	catch (std::exception& e)
	{
		std::cout << e.what() << '\n';
	}

	auto x = torch::randn({ 1, 784 }, torch::dtype(torch::kFloat).device(gpu));
	auto y = net->forward(x);

	std::cout << "dtype = " << y.dtype() << '\n';
	std::cout << y << '\n';


	net->to(gpu, torch::kHalf);
	x = x.to(torch::kHalf);
	y = net->forward(x);

	std::cout << "dtype = " << y.dtype() << '\n';
	std::cout << y << '\n';

	return 0;
}

int hole_puncher_client(std::shared_ptr<MiniCPM_V> net);

int main()
{
	//int frm_cnt, ht, wt;
	//float* patch_buffer;
	//return load_video("c:\\xfer\\3111331.mp4", &patch_buffer, &frm_cnt, &ht, &wt);
	//return LoadImage();

	int ret;
	char param_name[256];
	char* ch;

	HMODULE hMod = LoadLibraryA("torch_cuda.dll");

	if (!hMod)
	{
		std::cout << "LoadLibrary failed, GetLastError=" << GetLastError() << "\n";
	}

	if (torch::cuda::is_available())
	{
		if (!torch::cuda::cudnn_is_available())
		{
			std::cout << "CUDNN unavailable" << std::endl;
			//return -1;
		}
	}
	else
	{
		std::cout << "CUDA unavailable" << std::endl;
		return -1;
	}

	//return fp16test();

	torch::NoGradGuard no_grad;
	c10::InferenceMode guard(true);

	auto net = std::make_shared<MiniCPM_V>("");
	//net->to(torch::kCUDA);
	net->train(false);

	for (const auto& pair : net->named_parameters())
	{
		auto param = pair.value();

		std::cout << "Parameter name: " << pair.key() << std::endl;
		strcpy_s(param_name, sizeof(param_name), pair.key().c_str());

		ch = param_name + strlen(param_name);
		while (true)
		{
			if (*ch == '-')
			{
				*ch = '.';
			}
			ch--;
			if (ch == param_name)
			{
				break;
			}
		}

		/*
		cudaDeviceSynchronize();
		auto e = cudaGetLastError();
		if (e != cudaSuccess)
		{
			std::cerr << "Earlier CUDA error: " << cudaGetErrorString(e) << "\n";
		}
		*/
		
		strcat_s(param_name, sizeof(param_name), ".bin");
		ret = LoadPretrainedWeightsEx(param_name, param);

		/*
		if (device_type == torch::kCUDA)
		{
			ret = LoadPretrainedWeightsToGPU(param_name, param.contiguous().data_ptr(), param.numel() * sizeof(float));
		}
		else
		{
			ret = LoadPretrainedWeights(param_name, param.contiguous().data_ptr(), param.numel() * sizeof(float));
		}
		*/
		if (ret)
		{
			SpinForEver("Error loading weights\n");
		}
	}

	//net->to(torch::kCUDA);
	//net->to(torch::kHalf);

	net->train(true);

	cudaDeviceSynchronize();
	auto e = cudaGetLastError();
	if (e != cudaSuccess)
	{
		std::cerr << "Earlier CUDA error: " << cudaGetErrorString(e) << "\n";
	}


	return hole_puncher_client(net);

	char* output;
	char* summary;
	unsigned int output_len;

	output_len = 1000000;
	output = new char[output_len];
	summary = new char[output_len];
	while (true)
	{
		output_len = 1000000;
		//net->generate("c:\\xfer\\3111331.mp4", "Give a short description of the video.", output, &output_len);
		//net->generate("c:\\xfer\\3111331.mp4", "What is the color of the fence?", output, &output_len);
		net->generate("c:\\xfer\\temp.mp4", "Make your response brief. Answer the question about the video. Note: It is a video, not an image. Give a short description of the video.", output, &output_len);
		output[output_len] = '\0';
		printf("Response: %s\n", output);

		output_len = 1000000;
		summarize(output, summary, output_len);
		printf("Summarized response: %s\n", summary);
	}
	



	return 0;
}


int ReadDataFromFile(const char* pszFileName, void** ppvData, int* pcbDataSize)
{
	int iRet;
	HANDLE hFile = INVALID_HANDLE_VALUE;
	DWORD dwBytes;
	DWORD dwBytesRead;
	DWORD dwFileSize;
	char* pchData;

	hFile = CreateFileA(pszFileName, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);

	if (hFile == INVALID_HANDLE_VALUE)
	{
		iRet = GetLastError();
		goto Exit;
	}

	dwFileSize = GetFileSize(hFile, 0);
	pchData = new char[dwFileSize];
	if (!pchData)
	{
		assert(0);
		iRet = -1;
		goto Exit;
	}

	*ppvData = (void*)pchData;

	dwBytesRead = 0;

	while (dwBytesRead < dwFileSize)
	{
		ReadFile(hFile, pchData, dwFileSize, &dwBytes, NULL);
		dwBytesRead += dwBytes;
		pchData += dwBytes;
	}

	*pcbDataSize = dwBytesRead;

	CloseHandle(hFile);

	iRet = 0;

Exit:
	return iRet;
}

int WriteDataToFile(const char* file_name, void* data, size_t data_size)
{
	int ret;
	FILE* stream;
	size_t bytes;
	size_t bytes_written;
	char* char_data;

#if defined(WIN32) || defined(_WIN32) || defined(__WIN32__) || defined(__NT__)
	errno_t err;
	err = fopen_s(&stream, file_name, "wb");
	if (err)
	{
		ret = -1;
		goto Exit;
	}
#else
	stream = fopen(file_name, "wb");
	if (!stream)
	{
		ret = -1;
		goto Exit;
	}
#endif
	bytes_written = 0;
	char_data = (char*)data;

	while (bytes_written < data_size)
	{
		bytes = fwrite(char_data, sizeof(char), data_size - bytes_written, stream);
		bytes_written += bytes;
		char_data += bytes;
	}

	fclose(stream);

	ret = 0;
Exit:

	return ret;

}


int LoadPretrainedWeights(const char* filename, void* parameter_buffer, int size)
{
	char path[256];
	int ret;
	void* data;
	int file_size;

	sprintf_s(path, sizeof(path), "f:\\xfer\\minicpm-v_wts\\%s", filename);
	ret = ReadDataFromFile(path, &data, &file_size);

	if (ret)
	{
		printf("ReadDataFromFile failed!\n");
		return ret;
	}

	if (file_size != size)
	{
		printf("Wrong file size\n");
		return -1;
	}

	memcpy(parameter_buffer, data, size);

	delete data;
	return 0;
}


int CopyDataToGPU(void* gpu, void* host, size_t size)
{
	cudaMemcpy(gpu, host, size, cudaMemcpyHostToDevice);
	return 0;
}

int LoadPretrainedWeightsToGPU(const char* filename, void* parameter_buffer, int size, torch::Dtype dtype)
{
	char path[256];
	int ret;
	void* data;
	int file_size;

	sprintf_s(path, sizeof(path), "f:\\xfer\\minicpm-v_wts\\%s", filename);
	ret = ReadDataFromFile(path, &data, &file_size);
	if (ret)
	{
		printf("ReadDataFromFile failed!\n");
		return ret;
	}

	if (file_size != size)
	{
		printf("Wrong file size\n");
		return -1;
	}

	if (dtype == torch::kHalf)
	{
		int count = size / sizeof(float);
		at::Half* half_data = new at::Half[count];
		float* float_data = static_cast<float*>(data);

		for (int i = 0; i < count; ++i)
		{
			half_data[i] = static_cast<at::Half>(float_data[i]);
		}

		CopyDataToGPU(parameter_buffer, half_data, count * sizeof(at::Half));
		delete[] half_data;
		printf("half\n");
	}
	else
	{
		assert(dtype == torch::kFloat);
		CopyDataToGPU(parameter_buffer, data, size);
	}

	delete data;

	return 0;
}


int LoadPretrainedWeightsEx(const char* filename, torch::Tensor& param)
{
	int ret;

	if (param.device() == torch::kCPU)
	{
		ret = LoadPretrainedWeights(filename, param.contiguous().data_ptr(), param.numel() * sizeof(float));
	}
	else
	{
		int current_device;
		int param_device;

		cudaGetDevice(&current_device);
		param_device = param.device().index();

		if (param_device != current_device)
		{
			cudaSetDevice(param_device);
		}

		if (param.dtype() == torch::kHalf)
		{
			ret = LoadPretrainedWeightsToGPU(filename, param.contiguous().data_ptr(), param.numel() * sizeof(float), torch::kHalf);
		}
		else
		{
			ret = LoadPretrainedWeightsToGPU(filename, param.contiguous().data_ptr(), param.numel() * sizeof(float), torch::kFloat);
		}


		if (param_device != current_device)
		{
			cudaSetDevice(current_device);
		}

	}

	return ret;
}



void SpinForEver(const char* pszMessage)
{
	while (true)
	{
		printf("\r\n%s", pszMessage);
		std::this_thread::sleep_for(std::chrono::milliseconds(1000));
	}
}


float max_rel = -FLT_MAX;
int Compare(torch::Tensor x, const char* gtFile, float epsilon)
{
	//return 0;
	bool isContigous;
	torch::Tensor tensor;
	float* test_data;
	float* gt_data;
	int cbBytes;
	int len;
	int i;
	float max_delta = 0;
	int max_index = 1;

	tensor = x.to(torch::kFloat);
	tensor = tensor.to(torch::kCPU);

	isContigous = tensor.is_contiguous();
	if (!isContigous)
	{
		//SpinForEver("Not contiguous");
		tensor = tensor.contiguous();
	}

	test_data = (float*)tensor.data_ptr();
	ReadDataFromFile(gtFile, (void**)&gt_data, &cbBytes);

	len = cbBytes / sizeof(float);

	int xx = x.numel();

	int iLen = 1;
	int iSizesSize = x.sizes().size();
	for (i = 0; i < iSizesSize; i++)
	{
		iLen *= x.size(i);
	}


	if (len != iLen)
	{
		return -1;
	}


	for (i = 0; i < len; i++)
	{
		if (gt_data[i] != gt_data[i])
		{
			//assert(0);
			return -1;
		}
		if (test_data[i] != test_data[i])
		{
			//assert(0);
			return -1;
		}


		float delta = fabs(test_data[i] - gt_data[i]);
		float relative_error = fabs(delta / gt_data[i]) * 100.0f;
		if (relative_error > max_rel) max_rel = relative_error;
		if (max_rel > 100)
		{
			max_rel = max_rel;
		}

		if (delta > max_delta)
		{
			max_delta = delta;
			max_index = i;
		}

		if (delta > epsilon)
		{
			//continue;
			return -1;
		}
		if ((test_data[i] * gt_data[i]) < 0)
		{
			//assert(0);
			//return -1;
			i = i;
		}

		if (test_data[i] != 0)
		{
			i = i;
		}
	}

	return 0;
}


int Compare(float* test_data, float* gt_data, int len, float epsilon)
{
	int i;
	float max_delta = 0;
	int max_index = 1;

	for (i = 0; i < len; i++)
	{
		if (gt_data[i] != gt_data[i])
		{
			//assert(0);
			return -1;
		}
		if (test_data[i] != test_data[i])
		{
			//assert(0);
			return -1;
		}


		float delta = fabs(test_data[i] - gt_data[i]);
		float relative_error = fabs(delta / gt_data[i]) * 100.0f;
		if (relative_error > max_rel) max_rel = relative_error;
		if (max_rel > 100)
		{
			max_rel = max_rel;
		}

		if (delta > max_delta)
		{
			max_delta = delta;
			max_index = i;
		}

		if (delta > epsilon)
		{
			//continue;
			return -1;
		}
		if ((test_data[i] * gt_data[i]) < 0)
		{
			//assert(0);
			//return -1;
			i = i;
		}

		if (test_data[i] != 0)
		{
			i = i;
		}
	}

	return 0;
}


#include <opencv/cv.h>
#include <opencv/highgui.h>

void ConvertImageToCharBuffer(IplImage* IplFrame, unsigned char* pchImageBuffer)
{
	int x;
	int y;
	int z;
	int iHeight;
	int iWidth;
	int iDepth;

	if (IplFrame->widthStep == IplFrame->width * IplFrame->nChannels)
	{
		memcpy(pchImageBuffer, IplFrame->imageData, sizeof(unsigned char) * IplFrame->height * IplFrame->widthStep);
		return;
	}

	iHeight = IplFrame->height;
	iWidth = IplFrame->width;
	iDepth = IplFrame->nChannels;

	//
	// 
	// Flatten CV 'widthstep image'
	// Store as unsigned chars
	//
	//

	for (y = 0; y < iHeight; y++)
	{
		for (x = 0; x < iWidth; x++)
		{
			for (z = 0; z < iDepth; z++)
			{
				pchImageBuffer[y * iWidth * iDepth + x * iDepth + z] = (unsigned char)IplFrame->imageData[y * IplFrame->widthStep + x * iDepth + z];
			}

		}
	}

}

void DisplayImage(unsigned char* pdblImage, int iHeight, int iWidth, char* pszWindowName, int iChannels, int iWaitTime)
{
	IplImage* IplImg;
	int i;
	int j;
	int k;

	if (iHeight == 0)
	{
		iHeight = 480;
	}
	if (iWidth == 0)
	{
		iWidth = 640;
	}

	IplImg = cvCreateImage(cvSize(iWidth, iHeight), 8, iChannels);

	for (i = 0; i < iHeight; i++)
	{
		for (j = 0; j < iWidth; j++)
		{
			for (k = 0; k < iChannels; k++)
			{
				IplImg->imageData[i * IplImg->widthStep + j * iChannels + k] = (unsigned char)pdblImage[i * iWidth * iChannels + j * iChannels + iChannels - 1 - k];
				//IplImg->imageData[ i * IplImg->widthStep + j * iChannels + k] = (unsigned char)pdblImage[ i * iWidth * iChannels + j * iChannels + k];
			}
		}
	}

	cvNamedWindow(pszWindowName, CV_WINDOW_AUTOSIZE);
	cvShowImage(pszWindowName, IplImg);
	cvWaitKey(iWaitTime);

	cvReleaseImage(&IplImg);
}

void DisplayImage99(float* pdblImage, int iHeight, int iWidth, char* pszWindowName, int iChannels, int iWaitTime)
{
	IplImage* IplImg;
	int i;
	int j;
	int k;

	if (iHeight == 0)
	{
		iHeight = 480;
	}
	if (iWidth == 0)
	{
		iWidth = 640;
	}

	IplImg = cvCreateImage(cvSize(iWidth, iHeight), 8, iChannels);

	for (i = 0; i < iHeight; i++)
	{
		for (j = 0; j < iWidth; j++)
		{
			for (k = 0; k < iChannels; k++)
			{
				float val;
				//val = pdblImage[i * iWidth * iChannels + j * iChannels + iChannels - 1 - k];
				val = pdblImage[k * (iHeight * iWidth) + i * iWidth + j];
				val *= 0.5f;
				val += 0.5f;
				val *= 255.0f;

				IplImg->imageData[i * IplImg->widthStep + j * iChannels + iChannels - 1 - k] = (unsigned char)val;
				//IplImg->imageData[i * IplImg->widthStep + j * iChannels + k] = (unsigned char)pdblImage[i * iWidth * iChannels + j * iChannels + iChannels - 1 - k];
				//IplImg->imageData[ i * IplImg->widthStep + j * iChannels + k] = (unsigned char)pdblImage[ i * iWidth * iChannels + j * iChannels + k];
			}
		}
	}

	cvNamedWindow(pszWindowName, CV_WINDOW_AUTOSIZE);
	cvShowImage(pszWindowName, IplImg);
	cvWaitKey(iWaitTime);

	cvReleaseImage(&IplImg);
}

int ensure_divide(int length, int patch_size)
{
	int rounded = static_cast<int>(std::round(static_cast<float>(length) / patch_size)) * patch_size;
	return std::max(rounded, patch_size);
}


CvSize find_best_resize(CvSize original_size, int scale_resolution, int patch_size, bool allow_upscale = false)
{
	int width = original_size.width;
	int height = original_size.height;

	if ((width * height > scale_resolution * scale_resolution) || allow_upscale)
	{
		float r = static_cast<float>(width) / height;
		height = static_cast<int>(scale_resolution / std::sqrt(r));
		width = static_cast<int>(height * r);
	}

	int best_width = std::max(ensure_divide(width, patch_size), patch_size);
	int best_height = std::max(ensure_divide(height, patch_size), patch_size);

	return cvSize(best_width, best_height);
}


int load_video(const char* video_path, float** pch_buff, int* fr_cnt, int* ht, int* wt)
{
	constexpr int MAX_NUM_FRAMES = 32;
	int x;
	int y;
	int z;
	int idx = 0;

	*pch_buff = nullptr;
	*fr_cnt = 0;
	*ht = 0;
	*wt = 0;

	CvCapture* capture = cvCaptureFromFile(video_path);
	if (!capture)
	{
		fprintf(stderr, "Error: Cannot open video file %s\n", video_path);
		return -1;
	}

	double fps = cvGetCaptureProperty(capture, CV_CAP_PROP_FPS);
	int total_frames = (int)cvGetCaptureProperty(capture, CV_CAP_PROP_FRAME_COUNT);

	int interval = round(fps);  // 1 frame per second
	std::vector<int> frame_indices;

	for (int i = 0; i < total_frames; i += interval)
	{
		frame_indices.push_back(i);
	}

	// Uniformly sample if too many frames
	if (frame_indices.size() > MAX_NUM_FRAMES)
	{
		std::vector<int> sampled;
		double gap = (double)frame_indices.size() / MAX_NUM_FRAMES;
		for (int i = 0; i < MAX_NUM_FRAMES; ++i)
		{
			int idx = (int)(i * gap + gap / 2);
			sampled.push_back(frame_indices[idx]);
		}
		frame_indices = sampled;
	}

	int scale_resolution = 448;
	int patch_size = 14;
	int frame_count = frame_indices.size();
	printf("Frame count: %d\n", frame_count);

	int width = static_cast<int>(cvGetCaptureProperty(capture, CV_CAP_PROP_FRAME_WIDTH));
	int height = static_cast<int>(cvGetCaptureProperty(capture, CV_CAP_PROP_FRAME_HEIGHT));
	int depth = 3;

	CvSize original_size = cvSize(width, height);
	CvSize new_size = find_best_resize(original_size, scale_resolution, patch_size, true);

	width = new_size.width;
	height = new_size.height;

	float* patch_buffer = new float[frame_count * depth * width * height];

	unsigned char* pchImageBuffer = new unsigned char[depth * width * height];

	int len = height * width * depth;
	float* frm = new float[len];
	float* xfrm = new float[len];


	for (size_t i = 0; i < frame_count; ++i)
	{
		cvSetCaptureProperty(capture, CV_CAP_PROP_POS_FRAMES, frame_indices[i]);
		IplImage* frame = cvQueryFrame(capture);
		if (!frame)
		{
			fprintf(stderr, "Warning: Failed to grab frame %d\n", frame_indices[i]);
			continue;
		}

		IplImage* rgb = cvCreateImage(cvGetSize(frame), IPL_DEPTH_8U, 3);
		cvConvertImage(frame, rgb, CV_CVTIMG_SWAP_RB);

		IplImage* resized = cvCreateImage(new_size, IPL_DEPTH_8U, 3);
		cvResize(rgb, resized, CV_INTER_LINEAR);


		ConvertImageToCharBuffer(resized, pchImageBuffer);

		//DisplayImage(pchImageBuffer, 336, 602, "bubu", 3, 0);


		for (int j = 0; j < len; j++)
		{
			frm[j] = pchImageBuffer[j] / 255.0f;
			frm[j] = frm[j] - 0.5f;
			frm[j] = frm[j] / 0.5f;
		}


		for (y = 0; y < height; y++)
		{
			for (x = 0; x < width; x++)
			{
				for (z = 0; z < depth; z++)
				{
					xfrm[z * height * width + y * width + x] = frm[y * width * depth + x * depth + z];
				}
			}
		}

		generate_patches(xfrm, height, width, 14, 14, patch_buffer + idx * height * width);
		idx++;
		generate_patches(xfrm + height * width, height, width, 14, 14, patch_buffer + idx * height * width);
		idx++;
		generate_patches(xfrm + height * width * 2, height, width, 14, 14, patch_buffer + idx * height * width);
		idx++;

		cvReleaseImage(&rgb);
		cvReleaseImage(&resized);
	}

	/*
	float* gt;
	int cbsize;
	ReadDataFromFile("c:\\xfer\\minicpm-v_wts\\input.bin", (void**)&gt, &cbsize);
	Compare(patch_buffer, gt, 1032 * 14 * 14 * 3 * 18, 0.001f);
	*/

	*fr_cnt = frame_count;
	*ht = height;
	*wt = width;
	*pch_buff = patch_buffer;

	cvReleaseCapture(&capture);
	delete[] pchImageBuffer;
	delete[] frm;
	delete[] xfrm;

	return 0;
}

int Compare(float* x, int iLen, const char* gtFile, float epsilon)
{
	bool isContigous;
	torch::Tensor tensor;
	float* test_data;
	float* gt_data;
	int cbBytes;
	int i;
	int len;
	float max_delta = 0;
	int max_index = 1;

	test_data = x;
	ReadDataFromFile(gtFile, (void**)&gt_data, &cbBytes);

	len = cbBytes / sizeof(float);

	if (len != iLen)
	{
		return -1;
	}


	for (i = 0; i < len; i++)
	{
		if (gt_data[i] != gt_data[i])
		{
			//assert(0);
			return -1;
		}
		if (test_data[i] != test_data[i])
		{
			//assert(0);
			return -1;
		}


		float delta = fabs(test_data[i] - gt_data[i]);
		float relative_error = fabs(delta / gt_data[i]) * 100.0f;
		if (relative_error > max_rel) max_rel = relative_error;
		if (max_rel > 100)
		{
			max_rel = max_rel;
		}

		if (delta > max_delta)
		{
			max_delta = delta;
			max_index = i;
		}

		if (delta > epsilon)
		{
			//continue;
			return -1;
		}
		if ((test_data[i] * gt_data[i]) < 0)
		{
			//assert(0);
			//return -1;
			i = i;
		}

		if (test_data[i] != 0)
		{
			i = i;
		}
	}

	return 0;
}


void GeneratePosIds(int seq_len)
{
	int num_patches_per_side = 70;

	auto position_ids = torch::full({ 18, 1 * 1032 }, 0, torch::kLong);
	int32_t nb_patches_h = 1;
	int32_t nb_patches_w = seq_len;
	int ret;


	for (int i = 0; i < 18; i++)
	{
		auto boundaries = torch::arange(1.0f / num_patches_per_side, 1.0, 1.0f / num_patches_per_side, torch::kFloat);

		auto fractional_coords_h = torch::arange(0, 1.0f - 1e-6f, 1.0f / nb_patches_h, torch::kFloat);
		auto fractional_coords_w = torch::arange(0, 1.0f - 1e-6f, 1.0f / nb_patches_w, torch::kFloat);

		auto one_line = fractional_coords_w.to(torch::kFloat);
		ret = Compare(one_line, "e:\\shared\\one_line.bin", 0.0);


		ret = Compare(boundaries, "e:\\shared\\one_line3.bin", 0.0);

		auto bucket_coords_w = torch::bucketize(fractional_coords_w, boundaries, true);

		std::cout << bucket_coords_w.sizes() << "\n";

		auto one_line2 = bucket_coords_w.to(torch::kFloat);
		ret = Compare(one_line2, "e:\\shared\\one_line2.bin", 0.001f);

		//position_ids.index_put_({ i, p_attn_mask.view(-1).to(torch::kCPU) }, pos_ids);
		//auto pos_ids = (bucket_coords_h.unsqueeze(1) * num_patches_per_side + bucket_coords_w).flatten();
		//position_ids.index_put_({ batch_idx, p_attn_mask.view(-1).to(torch::kCPU) }, pos_ids);

		position_ids[i] = bucket_coords_w;
	}



	position_ids = position_ids.to(torch::kFloat);

	ret = Compare(position_ids, "f:\\shared\\minicpm-v_wts\\position_ids.bin", 0.001f);

	//int ret = Compare(position_ids, "e:\\shared\\position_ids.bin", 0.001f);

	//
	// now sure how all the crap above is not the same as what is below. Just do it 18 time to fill up position_ids
	//
	int j;
	double val = 0;
	float my_one[1032] = { 0 };
	double quotient = 70.0 / 1032;
	for (j = 0; j < 1032; j++)
	{
		if (j == 515)
		{
			j = j;
		}
		my_one[j] = (float)((int)(val));
		val += quotient;
	}
	ret = Compare(my_one, 1032, "e:\\shared\\one_line2.bin", 0.001f);



}


void get_patch(int patch_index, float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer);
void generate_patches(float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer);

int LoadImage()
{
	//GeneratePosIds(1032);
	//return 0;

	float* patch_buffer = new float[18 * 3 * 1032 * 14 * 14];
	int idx = 0;

	int i;
	int j;
	int ret;
	char filename[500];
	unsigned char* frames[18];
	int size;
	float* frm = new float[336 * 602 * 3];
	float* xfrm;
	int x;
	int y;
	int z;
	int height = 336;
	int width = 602;
	int depth = 3;
	int num_frames = 18;
	torch::Tensor patched;
	int patch_size = 14;
	int len;

	torch::nn::Unfold unfold(torch::nn::UnfoldOptions({ patch_size, patch_size }).stride({ patch_size, patch_size }));

	std::vector<std::pair<int32_t, int32_t>> tgt_sizes;

	torch::Tensor image_input = torch::empty({ num_frames, width * height / patch_size, patch_size * depth });

	len = height * width * depth;

	for (i = 0; i < num_frames; i++)
	{
		sprintf_s(filename, sizeof(filename), "f:\\shared\\minicpm-v_wts\\raw_pixs_%d.bin", i);
		ret = ReadDataFromFile(filename, (void**)&frames[i], &size);
		if (ret)
		{
			SpinForEver("Error reading pixel file");
		}

		for (j = 0; j < len; j++)
		{
			frm[j] = frames[i][j] / 255.0f;
			frm[j] = frm[j] - 0.5f;
			frm[j] = frm[j] / 0.5f;
		}

		xfrm = new float[len];
		for (y = 0; y < height; y++)
		{
			for (x = 0; x < width; x++)
			{
				for (z = 0; z < depth; z++)
				{
					xfrm[z * height * width + y * width + x] = frm[y * width * depth + x * depth + z];
				}
			}
		}

		/*
		patched = torch::from_blob(xfrm, {1, depth, height, width});

		std::cout << patched.sizes() << "\n";

		patched = unfold(patched);

		patched = patched.reshape({ depth, patch_size, patch_size, (height * width) / (patch_size * patch_size)});

		std::cout << patched.sizes() << "\n";

		patched = patched.permute({ 0, 1, 3, 2 }).reshape({ depth, patch_size, -1 });

		std::cout << patched.sizes() << "\n";

		patched = patched.reshape({ depth * patch_size, -1 });

		std::cout << patched.sizes() << "\n";

		patched = patched.permute({ 1, 0 });

		std::cout << patched.sizes() << "\n";


		tgt_sizes.emplace_back(height /patch_size, width / patch_size);

		image_input[i] = patched.squeeze(0);

		std::cout << image_input[i].sizes() << "\n";
		*/

		//---------------------------------------------------


		generate_patches(xfrm, 336, 602, 14, 14, patch_buffer + idx * 14 * 14 * 1032);
		idx++;
		generate_patches(xfrm + 336 * 602, 336, 602, 14, 14, patch_buffer + idx * 14 * 14 * 1032);
		idx++;
		generate_patches(xfrm + 336 * 602 * 2, 336, 602, 14, 14, patch_buffer + idx * 14 * 14 * 1032);
		idx++;


		//DisplayImage99(xfrm, 336, 602, "bubu", 3, 0);
		//DisplayImage99(patch_buffer, 14, 14, "patch", 1, 0);

		//float* gt;
		//int cbsize;

		//ReadDataFromFile("f:\\shared\\minicpm-v_wts\\input.bin", (void**)&gt, &cbsize);

		//DisplayImage99(gt, 14, 14, "video", 3, 0);

		//Compare(patch_buffer, gt + 1032 * 14 * 14 * 2, 1032 * 14 * 14, 0.001f);

		//Compare(patch_buffer, (float*)image_input[i].contiguous().data_ptr(), 14 * 14, 0.001f);
		//delete patch_buffer;
		//---------------------------------------------------
	}

	float* gt;
	int cbsize;

	ReadDataFromFile("f:\\shared\\minicpm-v_wts\\input.bin", (void**)&gt, &cbsize);
	Compare(patch_buffer, gt, 1032 * 14 * 14 * 3 * 18, 0.001f);



	image_input = image_input.permute({ 0, 2, 1 });

	image_input.reshape({ num_frames, depth, -1, width * height / patch_size });

	std::cout << image_input.sizes() << "\n";

	ret = Compare(image_input, "f:\\shared\\minicpm-v_wts\\input.bin", 0.001f);


	return 0;
}




void get_2d_sincos_pos_embed(float* pos_embed, int embed_dim, int image_h, int image_w)
{
	/* ---- basic checks ---- */
	if (embed_dim % 4)
	{
		fprintf(stderr, "embed_dim (%d) must be divisible by 4\n", embed_dim);
		exit(EXIT_FAILURE);
	}

	const int half_dim = embed_dim / 2;   /* per-axis length          */
	const int quarter_dim = embed_dim / 4;   /* # distinct frequencies  */

	float* omega = (float*)malloc(sizeof(float) * quarter_dim);
	if (!omega) { perror("malloc"); exit(EXIT_FAILURE); }

	for (int k = 0; k < quarter_dim; ++k)
		omega[k] = 1.f / powf(10000.f, (float)k / quarter_dim);

	for (int h = 0; h < image_h; ++h)
	{
		for (int w = 0; w < image_w; ++w)
		{

			float* vec = pos_embed + (h * image_w + w) * embed_dim;
			float* vec_x = vec;                    /* first  D/2  slots  */
			float* vec_y = vec + half_dim;         /* second D/2 slots   */

			/* ----- column (x) axis ----- */
			for (int k = 0; k < quarter_dim; ++k)
			{
				float phase = w * omega[k];
				vec_x[k] = sinf(phase);          /* all sines first  */
				vec_x[quarter_dim + k] = cosf(phase);          /* then all cosines */
			}

			/* ----- row (y) axis ----- */
			for (int k = 0; k < quarter_dim; ++k)
			{
				float phase = h * omega[k];
				vec_y[k] = sinf(phase);
				vec_y[quarter_dim + k] = cosf(phase);
			}
		}
	}

	free(omega);

	int ret = Compare(pos_embed, 70 * 70 * 4096, "f:\\shared\\minicpm-v_wts\\pos_embed.bin", 0.00001f);

}


void get_patch(int patch_index, float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer)
{
	int x;
	int y;
	int i;
	int j;
	int idx;

	int max_row = height / patch_height;
	int max_col = width / patch_width;
	int patches_per_row = width / patch_width;

	int patch_row = patch_index / patches_per_row;
	int patch_col = patch_index % patches_per_row;

	y = patch_row * patch_height;
	x = patch_col * patch_width;


	idx = 0;
	for (i = 0; i < patch_height; i++)
	{
		for (j = 0; j < patch_width; j++)
		{
			patch_buffer[idx++] = image[(y + i) * width + x + j];
		}
	}

}

void generate_patches(float* image, int height, int width, int patch_height, int patch_width, float* patch_buffer)
{
	if ((height % patch_height) || (width % patch_width))
	{
		assert(0);
	}

	int num_pathes;
	float* src;
	float* dst;
	int stride;
	int i;
	int j;
	int k;

	num_pathes = (height / patch_height) * (width / patch_width);

	src = image;
	dst = patch_buffer;
	stride = patch_height * width;

	for (i = 0; i < patch_height; i++)
	{
		src = image + i * width;
		for (j = 0; j < (height / patch_height); j++)
		{
			for (k = 0; k < width; k++)
			{
				*dst = src[k];
				dst++;
			}

			src += (patch_height * width);
		}
	}

}

void what_where(torch::Tensor t)
{
	std::cout << t.dtype() << "\n";
	std::cout << t.device() << "\n";
}



//-------------------------------------------------------------------------------------------------
//
// Hole pucher
// 
//-------------------------------------------------------------------------------------------------


static bool wait_readable(SOCKET s, int timeout_sec) {
	fd_set rfds; FD_ZERO(&rfds); FD_SET(s, &rfds);
	timeval tv; tv.tv_sec = timeout_sec; tv.tv_usec = 0;
	for (;;) {
		int r = select(0, &rfds, nullptr, nullptr, &tv);
		if (r > 0) return FD_ISSET(s, &rfds) != 0;
		if (r == 0) return false;                 // timeout
		int err = WSAGetLastError();
		if (err == WSAEINTR) continue;            // retry on interrupt
		return false;                              // other error
	}
}


static bool wait_writable(int fd, int timeout_sec)
{
	fd_set wfds;
	FD_ZERO(&wfds);
	FD_SET(fd, &wfds);
	timeval tv{ timeout_sec, 0 };
	for (;;)
	{
		int r = select(fd + 1, nullptr, &wfds, nullptr, &tv);
		if (r > 0) return FD_ISSET(fd, &wfds);
		if (r == 0) return false; // timeout
		if (errno == EINTR) continue;
		return false; // error
	}
}


static bool recv_all(SOCKET s, char* buf, int need, int timeout_sec) {
	int got = 0;
	while (got < need) {
		if (!wait_readable(s, timeout_sec)) return false;
		int n = recv(s, buf + got, need - got, 0);
		if (n == 0) return false;                 // peer closed
		if (n == SOCKET_ERROR) {
			int err = WSAGetLastError();
			if (err == WSAEINTR) continue;
			return false;
		}
		got += n;
	}
	return true;
}

// recv_with_timeout for Windows client
// Returns:
//   >0  = number of bytes read
//    0  = peer closed
//   -1  = error
//   -2  = timeout
static int recv_with_timeout(SOCKET s, void* buf, int cap, int timeout_sec)
{
	fd_set rfds;
	FD_ZERO(&rfds);
	FD_SET(s, &rfds);

	timeval tv;
	tv.tv_sec = timeout_sec;
	tv.tv_usec = 0;

	int r = select(0, &rfds, nullptr, nullptr, &tv);
	if (r == 0) return -2;  // timeout
	if (r < 0)  return -1;  // select error

	int n = recv(s, (char*)buf, cap, 0);
	if (n == 0)  return 0;  // peer closed
	if (n < 0)   return -1; // recv error

	return n;
}


// Receives one file: first a 32-bit big-endian size, then exactly that many bytes.
// Saves to "received_<index>.bin". Returns true on success, false on EOF/error.
static bool recv_one_file(SOCKET s, char* name, uint32_t len, int timeout_sec = 30)
{
	uint32_t size = len;

	// 2) open destination
	//char name[256];
	//_snprintf_s(name, sizeof(name), _TRUNCATE, "received_%u.mp4", file_index++);
	FILE* f = nullptr;
	if (fopen_s(&f, name, "wb") != 0 || !f) return false;

	// 3) pull exactly `size` bytes in chunks
	const int kBuf = 256 * 1024;
	static char buf[kBuf];
	uint32_t remaining = size;

	while (remaining) {
		int want = (remaining > (uint32_t)kBuf) ? kBuf : (int)remaining;
		if (!wait_readable(s, timeout_sec)) { fclose(f); remove(name); return false; }
		int n = recv(s, buf, want, 0);
		if (n == 0) { fclose(f); remove(name); return false; }
		if (n == SOCKET_ERROR) {
			int err = WSAGetLastError();
			if (err == WSAEINTR) continue;
			fclose(f); remove(name); return false;
		}
		size_t w = fwrite(buf, 1, (size_t)n, f);
		if (w != (size_t)n) { fclose(f); remove(name); return false; }
		remaining -= (uint32_t)n;
	}

	fclose(f);
	printf("Saved %u bytes to %s\n", size, name);
	return true;
}

static bool receive_data(SOCKET s, char* dst, int len, int timeout_sec = 30)
{
	return recv_all(s, dst, static_cast<int>(len), timeout_sec);
}

static bool send_assistant_response(SOCKET s, const char* response, uint32_t len, int timeout_sec = 10)
{
	uint32_t net_len = htonl(len);

	//length first
	int sent = send(s, (const char*)&net_len, sizeof(net_len), 0);
	if (sent != sizeof(net_len)) return false;

	// then the text
	const char* p = response;
	int left = len;

	while (left > 0)
	{
		fd_set wfds;
		FD_ZERO(&wfds);
		FD_SET(s, &wfds);
		timeval tv{ timeout_sec, 0 };
		int r = select(0, nullptr, &wfds, nullptr, &tv);
		if (r <= 0)
		{
			return false;
		}

		int n = send(s, p, left, 0);
		if (n <= 0) return false;

		p += n;
		left -= n;
	}
	return true;
}


int hole_puncher_client(std::shared_ptr<MiniCPM_V> net)
{
	int iRet;
	SOCKET socServer;
	int iResult;
	struct addrinfo* pAddrInfo = NULL;
	struct addrinfo hints;
	char prompt[1024];
	const int buffer_size = 1024;

	WSADATA wsaData;

	// Initialize Winsock
	iResult = WSAStartup(MAKEWORD(2, 2), &wsaData);
	if (iResult != 0)
	{
		printf("WSAStartup failed: %d\n", iResult);
		return 1;
	}

	ZeroMemory(&hints, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_protocol = IPPROTO_TCP;


	//iResult = getaddrinfo("192.168.0.186", "1024", &hints, &pAddrInfo);
	iResult = getaddrinfo("54.91.40.61", "1024", &hints, &pAddrInfo);
	if (iResult != 0)
	{
		printf("getaddrinfo failed: %d\n", iResult);
		iRet = -1;
		goto Exit;
	}

	socServer = socket(pAddrInfo->ai_family, pAddrInfo->ai_socktype, pAddrInfo->ai_protocol);
	if (socServer == INVALID_SOCKET)
	{
		printf("Error creating server socket(): %ld\n", WSAGetLastError());
		freeaddrinfo(pAddrInfo);
		iRet = -1;
		goto Exit;
	}

	// Connect to server
	iResult = connect(socServer, pAddrInfo->ai_addr, (int)pAddrInfo->ai_addrlen);
	if (iResult == SOCKET_ERROR)
	{
		printf("Error connecting to server connect(): %ld\n", WSAGetLastError());
		goto Exit;
	}
	else
	{
		printf("Connected!");

		static constexpr uint16_t kSignatureLen = 5;
		unsigned char signature[kSignatureLen] = { 0x14, 0x7d, 0x9c, 0xe5, 0xfd };

		wait_writable(socServer, 10);
		int xx = send(socServer, (const char*)signature, kSignatureLen, 0);
		printf("Signature sent [%d bytes]\n", xx);
	}


	// Enable keepalive
	BOOL yes;
	yes = TRUE;
	setsockopt(socServer, SOL_SOCKET, SO_KEEPALIVE, (char*)&yes, sizeof(yes));

	// Now configure idle/interval via SIO_KEEPALIVE_VALS
	struct tcp_keepalive ka;
	ka.onoff = 1;
	ka.keepalivetime = 30000;   // 30s idle (milliseconds)
	ka.keepaliveinterval = 10000; // 10s between probes (milliseconds)

	DWORD bytesReturned;
	if (WSAIoctl(socServer, SIO_KEEPALIVE_VALS, &ka, sizeof(ka), NULL, 0, &bytesReturned, NULL, NULL) == SOCKET_ERROR)
	{
		printf("WSAIoctl failed: %d\n", WSAGetLastError());
	}


	unsigned idx;
	idx = 0;
	bool succeeded;
	int error_count;
	int ret;
	error_count = 0;

	while (true)
	{
		uint32_t net_len = 0;

		if (error_count >= 5)
		{
			assert(0);
			break; // lost connection or out of application frame sync, bail so that connection can be restarted
		}

		ret = recv_with_timeout(socServer, reinterpret_cast<char*>(&net_len), 4, 120);
		if (ret <= 0)
		{
			if (ret == -2)
			{
				continue;
			}
			else
			{
				assert(0);
				break;
			}
		}

		uint32_t len = ntohl(net_len);

		unsigned char data_type;
		if (!receive_data(socServer, (char*)&data_type, 1))
		{
			error_count++;
			continue;
		}

		len--;


		unsigned char buffer[buffer_size];

		
		if (data_type == 0xff)
		{
			len = (len < (buffer_size-1)) ? len : (buffer_size-1);
			receive_data(socServer, (char*)buffer, len);

			if (buffer[0] == 0xbe &&
				buffer[1] == 0xab &&
				buffer[2] == 0xcf)
			{
				printf("Received heartbeat\n");
				continue;
			}
			else
			{
				error_count++;
			}
		}

		if (data_type == 0xfe) // user prompt
		{
			len = (len < (buffer_size - 1)) ? len : (buffer_size - 1);

			succeeded = receive_data(socServer, (char*)buffer, len);
			if (succeeded)
			{
				buffer[len] = '\0';
				printf("Got user prompt: %s [len = %d]\n", buffer, len);
			}
			else
			{
				error_count++;
			}
		}
		else
		{
			if (data_type == 0xfd) // video file
			{
				char* file_name = "temp.mp4";
				succeeded = recv_one_file(socServer, file_name, len);
				if (succeeded)
				{
					char output[1024+1];
					unsigned int output_len;
					output_len = sizeof(output) - 1;

					
					//sprintf_s(prompt, sizeof(prompt), "You are an assistant that answers questions about videos. Treat the input as a video sequence, not a static image. Base your answer only on what can actually be seen in the video, and avoid making up or guessing unseen details. If something is unclear, say so briefly. Keep your response concise, no more than one or two sentences, factual, and focused on the main visible actions or events. %s", (char*)buffer);
					sprintf_s(prompt, sizeof(prompt), "Answer the question about the video. Note: It is a video, not an image. Make your response brief. %s", (char*)buffer);
					//sprintf_s(prompt, sizeof(prompt), "Make your response brief. Answer the question about the video. Note: It is a video, not an image. %s", (char*)buffer);
					//sprintf_s(prompt, sizeof(prompt), "This response is as brief as possible. This is a video and not an image. %s", (char*)buffer);
					//sprintf_s(prompt, sizeof(prompt), "I will answer as briefly as possible. This is a video and not an image. %s", (char*)buffer);
					//sprintf_s(prompt, sizeof(prompt), "%s", (char*)buffer);
					printf("Full prompt: %s\n", prompt);

					net->generate(file_name, prompt, output, &output_len);

					output_len = (output_len < (sizeof(output) - 1)) ? output_len : (sizeof(output) - 1);

					//char message[128];
					//sprintf_s(message, sizeof(message), "Message from the remote compute unit [%d]!\n", idx);
					output[output_len] = '\0';
					printf("Response: %s\n", output);

					char summary[1024 + 1];
					if (summarize(output, summary, sizeof(output)))
					{
						send_assistant_response(socServer, output, output_len);
					}
					else
					{
						printf("Summary: %s\n\n", summary);
						send_assistant_response(socServer, summary, strlen(summary) + 1);
					}					
				}
				else
				{
					error_count++;
				}
			}
		}
	}


Exit:
	return 0;
}