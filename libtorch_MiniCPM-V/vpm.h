struct AttnBlock : public torch::nn::Cloneable<AttnBlock>
{
	AttnBlock(int hidden_dim, int num_heads, float drop_out_rate, torch::Device device, torch::Dtype dtype)
	{
		int mlp_ratio = 4;

		auto ln1 = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ hidden_dim }).elementwise_affine(true).eps(1e-06));
		ln1->to(device, dtype);
		lnorm1_ = register_module("layer_norm1", ln1);

		auto ln2 = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ hidden_dim }).elementwise_affine(true).eps(1e-06));
		ln2->to(device, dtype);
		lnorm2_ = register_module("layer_norm2", ln2);


		auto q = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(true));
		q->to(device, dtype);
		q_ = register_module("self_attn-q_proj", q);

		auto k = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(true));
		k->to(device, dtype);
		k_ = register_module("self_attn-k_proj", k);

		auto v = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(true));
		v->to(device, dtype);
		v_ = register_module("self_attn-v_proj", v);

		auto proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(true));
		proj->to(device, dtype);
		proj_ = register_module("self_attn-out_proj", proj);

		auto drop = torch::nn::Dropout(drop_out_rate);
		drop->to(device, dtype);
		drop_ = register_module("drop", drop);

		auto fc1 = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, 4304).bias(true));
		fc1->to(device, dtype);
		fc1_ = register_module("mlp-fc1", fc1); //*Note*: find out where 4304 comes from!

		auto fc2 = torch::nn::Linear(torch::nn::LinearOptions(4304, hidden_dim).bias(true));
		fc2->to(device, dtype);
		fc2_ = register_module("mlp-fc2", fc2);

		hidden_dim_ = hidden_dim / num_heads;
		num_heads_ = num_heads;

		scale_ = powf(hidden_dim / num_heads, -0.5f);
	}

	void reset() {};

	torch::Tensor mlp(torch::Tensor x)
	{
		x = fc1_(x);
		x = 0.5 * x * (1 + torch::tanh(std::sqrt(2 / M_PI) * (x + 0.044715 * torch::pow(x, 3))));
		//x = torch::gelu(x);
		x = fc2_(x);

		return x;
	}

	torch::Tensor attention(torch::Tensor x)
	{

		return x;
	}

	torch::Tensor forward(torch::Tensor x)
	{
		torch::Tensor residual;
		torch::Tensor query_states;
		torch::Tensor key_states;
		torch::Tensor value_states;
		torch::Tensor attn_weights;
		torch::Tensor attn_outputs;

		int batch_size;
		int q_len;

		batch_size = x.sizes()[0];
		q_len = x.sizes()[1];

		residual = x;

		x = lnorm1_(x);

		query_states = q_(x);
		key_states = k_(x);
		value_states = v_(x);


		query_states = query_states.view({ batch_size, q_len, num_heads_, hidden_dim_ }).transpose(1, 2);
		key_states = key_states.view({ batch_size, q_len, num_heads_, hidden_dim_ }).transpose(1, 2);
		value_states = value_states.view({ batch_size, q_len, num_heads_, hidden_dim_ }).transpose(1, 2);

		attn_weights = query_states.matmul(key_states.transpose(-2, -1)) * scale_;

		attn_weights = torch::softmax(attn_weights, -1);

		attn_weights = drop_(attn_weights);

		attn_outputs = attn_weights.matmul(value_states).transpose(1, 2).reshape({ batch_size, q_len, -1 });

		attn_outputs = proj_(attn_outputs);

		x = attn_outputs + residual;

		residual = x;

		x = lnorm2_(x);

		x = mlp(x);

		x = x + residual;

		//int ret = Compare(x, "f:\\shared\\minicpm-v_wts\\debug.bin", 0.001f);

		return x;
	}

	void to(const torch::Device device, bool non_blocking = false)
	{
		lnorm1_->to(device);
		lnorm2_->to(device);

		q_->to(device);
		k_->to(device);
		v_->to(device);

		//attn_drop_->to(device);
		//proj_drop_->to(device);
		proj_->to(device);
		fc1_->to(device);
		fc2_->to(device);
		drop_->to(device);
	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		lnorm1_->to(dtype);
		lnorm2_->to(dtype);

		q_->to(dtype);
		k_->to(dtype);
		v_->to(dtype);

		proj_->to(dtype);
		fc1_->to(dtype);
		fc2_->to(dtype);
		drop_->to(dtype);
	}

	void train(bool on)
	{
		lnorm1_->train(on);
		lnorm2_->train(on);

		q_->train(on);
		k_->train(on);
		v_->train(on);

		torch::nn::Module::train(on);
	}

private:
	torch::nn::LayerNorm lnorm1_{ nullptr };
	torch::nn::LayerNorm lnorm2_{ nullptr };

	torch::nn::Linear q_{ nullptr };
	torch::nn::Linear k_{ nullptr };
	torch::nn::Linear v_{ nullptr };


	//torch::nn::Dropout attn_drop_{ nullptr };
	//torch::nn::Dropout proj_drop_{ nullptr };
	torch::nn::Linear proj_{ nullptr };
	torch::nn::Linear fc1_{ nullptr };
	torch::nn::Linear fc2_{ nullptr };
	torch::nn::Dropout drop_{ nullptr };

	int num_heads_;
	int hidden_dim_;
	float scale_;
};


class vpm : public torch::nn::Cloneable<vpm>
{
public:
	vpm(uint32_t num_layers, torch::Device device, torch::Dtype dtype)
	{
		int i;
		char szName[256];
		patch_size_ = 14;
		embed_dim_ = 1152;
		image_size_ = 980;
		int num_heads = 16;
		float drop_out_rate = 0.0f;

		num_patches_per_side_ = image_size_ / patch_size_;
		num_patches_ = num_patches_per_side_ * num_patches_per_side_;
		num_positions_ = num_patches_;

		auto conv = torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 1152, 14).stride(14));
		conv->to(device, dtype);
		patch_embedding_ = register_module("embeddings-patch_embedding", conv);

		auto emb = torch::nn::Embedding(num_positions_, embed_dim_);
		emb->to(device, dtype);
		position_embedding_ = register_module("embeddings-position_embedding", emb);

		attn_block = new std::shared_ptr<AttnBlock>[num_layers];

		for (i = 0; i < num_layers; i++)
		{
			sprintf_s(szName, sizeof(szName), "encoder-layers-%d", i);
			attn_block[i] = register_module<AttnBlock>(szName, std::make_shared <AttnBlock>(embed_dim_, num_heads, drop_out_rate, device, dtype));
		}

		auto ln = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ embed_dim_ }).elementwise_affine(true).eps(1e-06));
		ln->to(device, dtype);
		post_lnorm_ = register_module("post_layernorm", ln);

		num_layers_ = num_layers;
	}

	~vpm() {}

	void reset() {};



	torch::Tensor forward(torch::Tensor x, torch::Tensor patch_attn_mask, torch::Tensor tgt_sizes)
	{
		torch::Tensor pos_embedding;
		int batch_size, max_im_h, max_im_w;
		int i;

		batch_size = x.sizes()[0];
		max_im_h = x.sizes()[2];
		max_im_w = x.sizes()[3];


		x = patch_embedding_(x).flatten(2).transpose(1, 2);


		//int ret = Compare(x, "f:\\shared\\minicpm-v_wts\\debug.bin", 0.005f);

		int max_nb_patches_w = max_im_w / patch_size_;
		int max_nb_patches_h = max_im_h / patch_size_;

		//----------------------------------------------------------------------------------------------
		auto boundaries = torch::arange(1.0 / num_patches_per_side_, 1.0, 1.0 / num_patches_per_side_);


		int nb_patches_h = max_im_h / patch_size_;
		int nb_patches_w = max_im_w / patch_size_;


		torch::Tensor fractional_coords_h = torch::arange(0.0, 1.0 - 1e-6, 1.0 / nb_patches_h, torch::kFloat);
		torch::Tensor fractional_coords_w = torch::arange(0.0, 1.0 - 1e-6, 1.0 / nb_patches_w, torch::kFloat);

		torch::Tensor bucket_coords_h = torch::bucketize(fractional_coords_h, boundaries, /*right=*/true);
		torch::Tensor bucket_coords_w = torch::bucketize(fractional_coords_w, boundaries, /*right=*/true);
		torch::Tensor pos_ids = (bucket_coords_h.unsqueeze(1) * num_patches_per_side_ + bucket_coords_w).flatten();

		pos_ids = pos_ids.view({ 1, nb_patches_w }).expand({ batch_size, nb_patches_w });

		//std::cout << pos_ids.sizes() << "\n";
		//std::cout << pos_ids[0] << "\n";
		//std::cout << pos_ids[1] << "\n";
		//Compare(pos_ids, "f:\\shared\\minicpm-v_wts\\position_ids.bin", 0.005f);

		//----------------------------------------------------------------------------------------------


		auto position_ids = torch::full({ batch_size, max_nb_patches_h * max_nb_patches_w }, 0);

		/*
		torch::Tensor pos_ids;
		pos_ids = torch::empty({ 18, 1032 }); // just sayin, 24 * 43 * 14 = 14448
		LoadPretrainedWeights("position_ids.bin", pos_ids.contiguous().data_ptr(), pos_ids.numel() * sizeof(float));
		*/

		position_ids = pos_ids.to(torch::kInt).to(x.device());
		//std::cout << position_ids[0] << "\n";
		//std::cout << position_ids[1] << "\n";

		pos_embedding = position_embedding_(position_ids);

		x = x + pos_embedding;

		//int ret = Compare(x, "f:\\shared\\minicpm-v_wts\\debug.bin", 0.005f);

		//*Note*: do this if attention mask is 'necessary'
		//if not torch.any(~patch_attention_mask) :
		//	patch_attention_mask = None
		//elif not self._use_flash_attention_2 :
		//	patch_attention_mask = _prepare_4d_attention_mask(patch_attention_mask, hidden_states.dtype)


		for (i = 0; i < num_layers_; i++)
		{
			//printf("layer %d\n", i);
			x = attn_block[i]->forward(x);
		}

		x = post_lnorm_(x);

		return x;
	}


	void to(const torch::Device device, bool non_blocking = false)
	{
		int i;

		patch_embedding_->to(device);
		position_embedding_->to(device);
		post_lnorm_->to(device);

		for (i = 0; i < num_layers_; i++)
		{
			attn_block[i]->to(device);
		}

	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		int i;

		patch_embedding_->to(dtype);
		position_embedding_->to(dtype);
		post_lnorm_->to(dtype);

		for (i = 0; i < num_layers_; i++)
		{
			attn_block[i]->to(dtype);
		}
	}


	void train(bool on)
	{
		int i;

		patch_embedding_->train(on);
		position_embedding_->train(on);
		post_lnorm_->train(on);

		for (i = 0; i < num_layers_; i++)
		{
			attn_block[i]->train(on);
		}

		torch::nn::Module::train(on);
	}

private:
	torch::nn::Conv2d patch_embedding_{ nullptr };
	torch::nn::Embedding position_embedding_{ nullptr };
	torch::nn::LayerNorm post_lnorm_{ nullptr };

	std::shared_ptr<AttnBlock>* attn_block;

	int patch_size_;
	int embed_dim_;
	int image_size_;

	int num_patches_per_side_;
	int num_patches_;
	int num_positions_;
	int num_layers_;
};



