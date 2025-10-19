class feature_cache
{
public:
	// Members
	int _max_layers = 0;
	int64_t _seen_tokens = 0;
	std::vector<torch::Tensor> key_cache;
	std::vector<torch::Tensor> value_cache;

	// Method
	std::tuple<torch::Tensor, torch::Tensor> update_cache(int64_t layer_idx, torch::Tensor key_states, torch::Tensor value_states)
	{
		if (layer_idx == (_max_layers - 1))
		{
			this->_seen_tokens += key_states.size(-2);
		}

		// Update the cache
		if (this->key_cache.size() <= layer_idx)
		{
			this->key_cache.push_back(key_states);
			this->value_cache.push_back(value_states);
		}
		else
		{
			this->key_cache[layer_idx] = torch::cat({ this->key_cache[layer_idx], key_states }, /*dim=*/-2);
			this->value_cache[layer_idx] = torch::cat({ this->value_cache[layer_idx], value_states }, /*dim=*/-2);
		}

		// Return the updated key and value cache tensors at the current layer index
		return std::make_tuple(this->key_cache[layer_idx], this->value_cache[layer_idx]);
	}

	void set_max_layers(int max_layers)
	{
		_max_layers = max_layers;
	}

	void clear()
	{
		_seen_tokens = 0;
		key_cache.clear();
		value_cache.clear();
	}
};

class feature_cachexx
{
public:
	struct KV 
	{
		torch::Tensor k;   //  [B, h, T, d]
		torch::Tensor v;   //  [B, h, T, d]
	};

	// one slot per transformer layer
	std::vector<KV> layers;
	int64_t seen_tokens = 0;

	/**  Append the key/value that belong to this step and
	 *   return a view that contains ALL keys/values so far.       */
	std::pair<torch::Tensor, torch::Tensor> append(int64_t layer_idx,
			const torch::Tensor& k_step,   //  [B, h_kv, 1, d]
			const torch::Tensor& v_step)   //  [B, h_kv, 1, d]
	{
		if (layer_idx == 0)                       // update sequence length once
			seen_tokens += k_step.size(-2);       // (=1 in generation mode)

		if (layer_idx >= (int64_t)layers.size())
			layers.resize(layer_idx + 1);         // lazy grow

		KV& slot = layers[layer_idx];
		if (!slot.k.defined()) {                  // first token
			slot.k = k_step;
			slot.v = v_step;
		}
		else 
		{                                  // append new time-step
			slot.k = torch::cat({ slot.k, k_step }, /*dim=*/-2);
			slot.v = torch::cat({ slot.v, v_step }, /*dim=*/-2);
		}
		return { slot.k, slot.v };
	}

	void clear() 
	{
		layers.clear();
		seen_tokens = 0;
	}
};


struct LLaMABlock : public torch::nn::Cloneable<LLaMABlock>
{
	LLaMABlock(int hidden_dim, int num_heads, int head_dim, int mlp_intermediate_dim, int num_key_value_heads, float drop_out_rate, feature_cache* kv_cache, torch::Device device, torch::Dtype dtype)
	{
		int base = 500000;
		eps_ = 1e-05;

		auto opts = torch::TensorOptions().dtype(dtype).device(device);

		rms_norm_weight_ = register_parameter("input_layernorm-weight", torch::rand({ hidden_dim }, opts));
		post_attention_rms_norm_weight_ = register_parameter("post_attention_layernorm-weight", torch::rand({ hidden_dim }, opts));

		auto q_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(false));
		q_proj->to(device, dtype);
		q_proj_ = register_module("self_attn-q_proj", q_proj);

		auto k_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, num_key_value_heads * head_dim).bias(false));
		k_proj->to(device, dtype);
		k_proj_ = register_module("self_attn-k_proj", k_proj);

		auto v_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, num_key_value_heads * head_dim).bias(false));
		v_proj->to(device, dtype);
		v_proj_ = register_module("self_attn-v_proj", v_proj);

		auto o_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, hidden_dim).bias(false));
		o_proj->to(device, dtype);
		o_proj_ = register_module("self_attn-o_proj", o_proj);

		auto gate_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, mlp_intermediate_dim).bias(false));
		gate_proj->to(device, dtype);
		gate_proj_ = register_module("mlp-gate_proj", gate_proj);

		auto up_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, mlp_intermediate_dim).bias(false));
		up_proj->to(device, dtype);
		up_proj_ = register_module("mlp-up_proj", up_proj);

		auto down_proj = torch::nn::Linear(torch::nn::LinearOptions(mlp_intermediate_dim, hidden_dim).bias(false));
		down_proj->to(device, dtype);
		down_proj_ = register_module("mlp-down_proj", down_proj);

		auto arange_tensor = torch::arange(0, head_dim, 2, torch::kInt64).to(torch::kFloat);
		arange_tensor = 1.0 / torch::pow(base, arange_tensor / head_dim);
		arange_tensor = arange_tensor.to(device, dtype);
		inv_freq_ = register_buffer("inv_freq_", arange_tensor).set_requires_grad(false);


		num_heads_ = num_heads;
		head_dim_ = head_dim;
		num_key_value_heads_ = num_key_value_heads;
		num_key_value_groups_ = num_heads_ / num_key_value_heads_; //Note: where did this come from?

		hidden_size_ = hidden_dim;
		kv_cache_ = kv_cache;
	}

	void reset() {};

	torch::Tensor RMS_Norm(torch::Tensor x)
	{
		auto variance = x.pow(2).mean(-1, /*keepdim=*/true);
		x = x * torch::rsqrt(variance + eps_);
		x = rms_norm_weight_ * x;
		return x;
	}

	torch::Tensor post_attention_RMS_Norm(torch::Tensor x)
	{
		auto variance = x.pow(2).mean(-1, /*keepdim=*/true);
		x = x * torch::rsqrt(variance + eps_);
		x = post_attention_rms_norm_weight_ * x;

		return x;
	}

	torch::Tensor mlp(torch::Tensor x)
	{
		x = torch::nn::functional::silu(gate_proj_(x)) * up_proj_(x);
		x = down_proj_(x);
		//int ret = Compare(x, "f:\\shared\\minicpm-v_wts\\debug.bin", 0.001f);
		return x;
	}



	std::tuple<torch::Tensor, torch::Tensor> rotary_emb(torch::Tensor position_ids, torch::Dtype dtype)
	{
		auto inv_freq_expanded = inv_freq_.unsqueeze(0).unsqueeze(2).to(dtype).expand({ position_ids.size(0), -1, 1 });
		inv_freq_expanded.to(position_ids.device());

		position_ids = position_ids.to(position_ids.device());
		auto position_ids_expanded = position_ids.unsqueeze(1).to(dtype);

		auto freqs = torch::matmul(inv_freq_expanded.to(dtype), position_ids_expanded).transpose(1, 2);
		auto emb = torch::cat({ freqs, freqs }, -1);

		auto cos = emb.cos();
		auto sin = emb.sin();

		return std::make_tuple(cos, sin);
	}


	torch::Tensor rotate_half(const torch::Tensor& x)
	{
		// Calculate the split index along the last dimension
		int64_t split_size = x.size(-1) / 2;

		// Use torch::indexing::Ellipsis and torch::indexing::Slice for slicing
		using torch::indexing::Slice;
		using torch::indexing::Ellipsis;
		using torch::indexing::None;

		// Slice x to get x1: x[..., :split_size]
		auto x1 = x.index({ Ellipsis, Slice(None, split_size) });

		// Slice x to get x2: x[..., split_size:]
		auto x2 = x.index({ Ellipsis, Slice(split_size, None) });

		// Concatenate -x2 and x1 along the last dimension
		return torch::cat({ -x2, x1 }, /*dim=*/-1);
	}

	std::tuple<torch::Tensor, torch::Tensor> apply_rotary_pos_emb(torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin, int64_t unsqueeze_dim = 1)
	{
		// Unsqueeze cos and sin
		cos = cos.unsqueeze(unsqueeze_dim);
		sin = sin.unsqueeze(unsqueeze_dim);

		// Apply rotary positional embedding to q and k
		auto q_embed = (q * cos) + (rotate_half(q) * sin);
		auto k_embed = (k * cos) + (rotate_half(k) * sin);

		// Return the embedded q and k tensors
		return std::make_tuple(q_embed, k_embed);
	}

	torch::Tensor repeat_kv(const torch::Tensor& hidden_states, int64_t n_rep)
	{
		// Get the dimensions of the hidden_states tensor
		auto sizes = hidden_states.sizes();
		int64_t batch = sizes[0];
		int64_t num_key_value_heads = sizes[1];
		int64_t slen = sizes[2];
		int64_t head_dim = sizes[3];

		if (n_rep == 1)
		{
			return hidden_states;
		}

		// Add a new dimension at position 2
		auto expanded_hidden_states = hidden_states.unsqueeze(2);

		// Expand the tensor to the desired shape
		expanded_hidden_states = expanded_hidden_states.expand({ batch, num_key_value_heads, n_rep, slen, head_dim });

		// Reshape the tensor to merge num_key_value_heads and n_rep
		return expanded_hidden_states.reshape({ batch, num_key_value_heads * n_rep, slen, head_dim });
	}


	torch::Tensor scaled_dot_product_attention(
		const torch::Tensor& query,
		torch::Tensor key,
		torch::Tensor value,
		const c10::optional<torch::Tensor>& attn_mask = c10::nullopt,
		double dropout_p = 0.0,
		bool is_causal = true,
		c10::optional<double> scale = c10::nullopt,
		bool enable_gqa = false
	)
	{
		// Get sizes
		int64_t L = query.size(-2);
		int64_t S = key.size(-2);

		// Compute scale factor
		double scale_factor = scale.has_value() ? scale.value() : 1.0 / std::sqrt(query.size(-1));

		// Create attn_bias tensor
		torch::Tensor attn_bias = torch::zeros({ L, S }, query.options());
		//attn_bias = attn_bias.to(query.device());

		//std::cout << attn_bias.dtype() << "\n";
		//std::cout << attn_bias.device() << "\n";



		// Handle causal masking
		if (is_causal) {
			TORCH_CHECK(!attn_mask.has_value(), "attn_mask should be None when is_causal is True");
			torch::Tensor temp_mask = torch::ones({ L, S }, torch::dtype(torch::kBool));
			temp_mask = temp_mask.tril(0);
			temp_mask = temp_mask.to(query.device());
			attn_bias.masked_fill_(~temp_mask, -std::numeric_limits<float>::infinity());
			attn_bias = attn_bias.to(query.dtype());
		}

		// Handle attn_mask
		if (attn_mask.has_value()) {
			torch::Tensor mask = attn_mask.value();
			if (mask.dtype() == torch::kBool) {
				attn_bias.masked_fill_(~mask, -std::numeric_limits<float>::infinity());
			}
			else {
				attn_bias += mask;
			}
		}

		// Handle enable_gqa
		if (enable_gqa) {
			int64_t query_heads = query.size(-3);
			int64_t key_heads = key.size(-3);
			int64_t repeat_times = query_heads / key_heads;
			key = key.repeat_interleave(repeat_times, /*dim=*/-3);
			value = value.repeat_interleave(repeat_times, /*dim=*/-3);
		}

		// Compute attention weights
		torch::Tensor attn_weight = torch::matmul(query, key.transpose(-2, -1)) * scale_factor;
		attn_weight += attn_bias;

		// Apply softmax
		attn_weight = torch::softmax(attn_weight, -1);

		// Apply dropout if training
		bool is_training = torch::autograd::GradMode::is_enabled();
		if (is_training && dropout_p > 0.0) {
			attn_weight = torch::dropout(attn_weight, dropout_p, /*train=*/true);
		}

		// Compute attention output
		torch::Tensor output = torch::matmul(attn_weight, value);

		return output;
	}


	torch::Tensor attention_that_works_hack(torch::Tensor hidden_states, torch::Tensor attention_mask, torch::Tensor position_ids, int layer_index)
	{
		torch::Tensor query_states;
		torch::Tensor key_states;
		torch::Tensor value_states;
		int bsz;
		int q_len;

		bsz = hidden_states.sizes()[0];
		q_len = hidden_states.sizes()[1];

		query_states = q_proj_(hidden_states);
		key_states = k_proj_(hidden_states);
		value_states = v_proj_(hidden_states);


		query_states = query_states.view({ bsz, q_len, num_heads_, head_dim_ }).transpose(1, 2);
		key_states = key_states.view({ bsz, q_len, num_key_value_heads_, head_dim_ }).transpose(1, 2);
		value_states = value_states.view({ bsz, q_len, num_key_value_heads_, head_dim_ }).transpose(1, 2);


		std::tuple<torch::Tensor, torch::Tensor> output = rotary_emb(position_ids, hidden_states.scalar_type());
		torch::Tensor cos = std::get<0>(output);
		torch::Tensor sin = std::get<1>(output);

		std::tuple<torch::Tensor, torch::Tensor> output2 = apply_rotary_pos_emb(query_states, key_states, cos, sin);
		query_states = std::get<0>(output2);
		key_states = std::get<1>(output2);


		//std::tuple<torch::Tensor, torch::Tensor> output3 = kv_cache_->update_cache(layer_index, key_states, value_states);
		//key_states = std::get<0>(output3);
		//value_states = std::get<1>(output3);
		//std::cout << key_states.sizes() << " : " << value_states.sizes() << "\n";

		key_states = repeat_kv(key_states, num_key_value_groups_);
		value_states = repeat_kv(value_states, num_key_value_groups_);


		torch::Tensor attn_output = scaled_dot_product_attention(query_states, key_states, value_states);


		attn_output = attn_output.transpose(1, 2).contiguous();
		attn_output = attn_output.view({ bsz, q_len, hidden_size_ });

		attn_output = o_proj_(attn_output);


		return attn_output;
	}

	torch::Tensor attention(torch::Tensor hidden_states, torch::Tensor attention_mask, torch::Tensor position_ids, int layer_index)
	{
		torch::Tensor query_states;
		torch::Tensor key_states;
		torch::Tensor value_states;
		int bsz;
		int q_len;


		bsz = hidden_states.sizes()[0];
		q_len = hidden_states.sizes()[1];

		/*
		try
		{
			query_states = q_proj_(hidden_states);
		}
		catch (std::exception& e)
		{
			std::cout << e.what() << '\n';
		}
		*/


		query_states = q_proj_(hidden_states);
		key_states = k_proj_(hidden_states);
		value_states = v_proj_(hidden_states);


		query_states = query_states.view({ bsz, q_len, num_heads_, head_dim_ }).transpose(1, 2);
		key_states = key_states.view({ bsz, q_len, num_key_value_heads_, head_dim_ }).transpose(1, 2);
		value_states = value_states.view({ bsz, q_len, num_key_value_heads_, head_dim_ }).transpose(1, 2);

		std::tuple<torch::Tensor, torch::Tensor> output = rotary_emb(position_ids, hidden_states.scalar_type());
		torch::Tensor cos = std::get<0>(output);
		torch::Tensor sin = std::get<1>(output);

		/*		
		std::cout << cos.dtype() << "\n";
		std::cout << cos.device() << "\n";

		std::cout << query_states.dtype() << "\n";
		std::cout << query_states.device() << "\n";

		std::cout << key_states.dtype() << "\n";
		std::cout << key_states.device() << "\n";
		*/

		std::tuple<torch::Tensor, torch::Tensor> output2 = apply_rotary_pos_emb(query_states, key_states, cos, sin);
		query_states = std::get<0>(output2);
		key_states = std::get<1>(output2);


		int prev_len = kv_cache_->_seen_tokens;

		std::tuple<torch::Tensor, torch::Tensor> output3 = kv_cache_->update_cache(layer_index, key_states, value_states);
		key_states = std::get<0>(output3);
		value_states = std::get<1>(output3);
		//std::cout << key_states.sizes() << " : " << value_states.sizes() << "\n";

		key_states = repeat_kv(key_states, num_key_value_groups_);
		value_states = repeat_kv(value_states, num_key_value_groups_);

		double drop_out_rate = 0.0;


		torch::Tensor attn_output;

		if (prev_len)
		{
			auto causal_mask = torch::triu(torch::full({ q_len, q_len + prev_len }, -std::numeric_limits<float>::infinity(), hidden_states.options()), 1 + prev_len);
			causal_mask = causal_mask.unsqueeze(0).unsqueeze(0);

			attn_output = at::scaled_dot_product_attention(	query_states, key_states, value_states, causal_mask, drop_out_rate, false);
		}
		else
		{
			attn_output = at::scaled_dot_product_attention(query_states, key_states, value_states, c10::nullopt, drop_out_rate, true);
		}
		

		attn_output = attn_output.transpose(1, 2).contiguous();
		attn_output = attn_output.view({ bsz, q_len, hidden_size_ });

		attn_output = o_proj_(attn_output);


		return attn_output;

	}

	torch::Tensor forward(torch::Tensor x, torch::Tensor attention_mask, int layer_index)
	{
		torch::Tensor residual;
		
		int64_t offset;
		
		offset = kv_cache_->_seen_tokens;

		torch::Tensor position_ids = torch::arange(offset, offset + x.sizes()[1], torch::kInt64);
		
		position_ids = position_ids.unsqueeze(0);

		position_ids = position_ids.to(x.device());

		residual = x;

		x = x.to(torch::kFloat);
		x = RMS_Norm(x);
		x = x.to(residual.dtype());

		x = attention(x, attention_mask, position_ids, layer_index);

		x = residual + x;

		residual = x;

		x = x.to(torch::kFloat);
		x = post_attention_RMS_Norm(x);
		x = x.to(residual.dtype());

		x = mlp(x);

		x = residual + x;

		return x;
	}

	void to(const torch::Device device, bool non_blocking = false)
	{
		rms_norm_weight_ = rms_norm_weight_.to(device);
		post_attention_rms_norm_weight_ = post_attention_rms_norm_weight_.to(device);

		q_proj_->to(device);
		k_proj_->to(device);
		v_proj_->to(device);
		o_proj_->to(device);


		gate_proj_->to(device);
		up_proj_->to(device);
		down_proj_->to(device);

		inv_freq_ = inv_freq_.to(device);

		to(torch::kHalf);
	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		rms_norm_weight_ = rms_norm_weight_.to(dtype);
		post_attention_rms_norm_weight_ = post_attention_rms_norm_weight_.to(dtype);

		q_proj_->to(dtype);
		k_proj_->to(dtype);
		v_proj_->to(dtype);
		o_proj_->to(dtype);


		gate_proj_->to(dtype);
		up_proj_->to(dtype);
		down_proj_->to(dtype);

		inv_freq_ = inv_freq_.to(dtype);
	}

	void train(bool on)
	{
		q_proj_->train(on);
		k_proj_->train(on);
		v_proj_->train(on);
		o_proj_->train(on);

		gate_proj_->train(on);
		up_proj_->train(on);
		down_proj_->train(on);

		torch::nn::Module::train(on);
	}

private:
	float eps_;
	torch::Tensor rms_norm_weight_;
	torch::Tensor post_attention_rms_norm_weight_;

	torch::nn::Linear q_proj_{ nullptr };
	torch::nn::Linear k_proj_{ nullptr };
	torch::nn::Linear v_proj_{ nullptr };
	torch::nn::Linear o_proj_{ nullptr };


	torch::nn::Linear gate_proj_{ nullptr };
	torch::nn::Linear up_proj_{ nullptr };
	torch::nn::Linear down_proj_{ nullptr };

	torch::Tensor inv_freq_;

	int num_heads_;
	int head_dim_;
	int num_key_value_heads_;
	int num_key_value_groups_;
	int hidden_size_;

	feature_cache* kv_cache_;
};


struct LLaMA : public torch::nn::Cloneable<LLaMA>
{
	LLaMA(int num_levels, int embed_dim, int vocab_size, int num_heads, int head_dim, int mlp_intermediate_dim, int num_key_value_heads, float drop_out_rate, torch::Device device, torch::Dtype dtype)
	{
		char szName[256];
		int i;

		eps_ = 1e-05;
		num_levels_ = num_levels;
		vocab_size_ = vocab_size;
		embed_dim_ = embed_dim;

		attn_block = new std::shared_ptr<LLaMABlock>[num_levels_];
		/*
		for (i = 0; i < num_levels_; i++)
		{
			sprintf_s(szName, sizeof(szName), "model-layers-%d", i);
			attn_block[i] = register_module<LLaMABlock>(szName, std::make_shared <LLaMABlock>(embed_dim, num_heads, head_dim, mlp_intermediate_dim, num_key_value_heads, drop_out_rate, &kv_cache_, device, dtype));
		}
		*/
		for (i = 0; i < num_levels_; i++)
		{
			if (i < 10)
			{
				sprintf_s(szName, sizeof(szName), "model-layers-%d", i);
				attn_block[i] = register_module<LLaMABlock>(szName, std::make_shared <LLaMABlock>(embed_dim, num_heads, head_dim, mlp_intermediate_dim, num_key_value_heads, drop_out_rate, &kv_cache_, torch::Device(torch::kCUDA, 1), torch::kHalf)); // TODO: dtye fixme
				//attn_block[i] = register_module<LLaMABlock>(szName, std::make_shared <LLaMABlock>(embed_dim, num_heads, head_dim, mlp_intermediate_dim, num_key_value_heads, drop_out_rate, &kv_cache_, torch::Device(torch::kCPU, 0), torch::kFloat)); // TODO: dtye fixme
			} 
			else
			{
				sprintf_s(szName, sizeof(szName), "model-layers-%d", i);
				attn_block[i] = register_module<LLaMABlock>(szName, std::make_shared <LLaMABlock>(embed_dim, num_heads, head_dim, mlp_intermediate_dim, num_key_value_heads, drop_out_rate, &kv_cache_, device, dtype));
			}
		}

		auto opts = torch::TensorOptions().dtype(dtype).device(device);
		norm_weight_ = register_parameter("model-norm-weight", torch::empty({ embed_dim }, opts));

		auto lm_head = torch::nn::Linear(torch::nn::LinearOptions(embed_dim, vocab_size_).bias(false));
		lm_head->to(device, dtype);
		lm_head_ = register_module("lm_head", lm_head);

		auto embed_tokens = torch::nn::Embedding(vocab_size_, embed_dim);
		embed_tokens->to(device, dtype);
		embed_tokens_ = register_module("model-embed_tokens", embed_tokens);

		kv_cache_.set_max_layers(num_levels);
	}

	void reset() {};

	torch::Tensor Norm(torch::Tensor x)
	{
		auto variance = x.pow(2).mean(-1, /*keepdim=*/true);
		x = x * torch::rsqrt(variance + eps_);
		x = norm_weight_ * x;

		return x;
	}


	torch::Tensor forward(torch::Tensor embeddings, torch::Tensor attn_mask)
	{
		int i;
		torch::Tensor hidden_states;

		hidden_states = embeddings;

		for (i = 0; i < num_levels_; i++)
		{
			if (i == 0)
			{
				//hidden_states = hidden_states.to(device_a, dtype_a);
				//hidden_states = hidden_states.to(device_b, dtype_b);
				hidden_states = hidden_states.to(torch::Device(torch::kCUDA, 1), torch::kHalf);			
			}

			if (i == 10)
			{
				hidden_states = hidden_states.to(device_c, dtype_c);
			}

			hidden_states = attn_block[i]->forward(hidden_states, attn_mask, i);
		}

		return hidden_states;
	}



	int xxgenerate(torch::Tensor prompt_embeddings, const std::vector<int>& end_conditions, unsigned int* output, unsigned int* output_len)
	{
		torch::Tensor logits;
		int i;
		int token_count = 0;
		unsigned int buffer_size = *output_len;

		kv_cache_.clear();

		torch::Tensor attn_mask;

		torch::Tensor hidden_states = prompt_embeddings;
		torch::Tensor x = hidden_states;

		while (true)
		{
			hidden_states = forward(hidden_states, attn_mask);

			hidden_states = Norm(hidden_states);

			logits = lm_head_(hidden_states);

			logits = logits.to(torch::kCPU, torch::kFloat);

			float* test_data;
			test_data = (float*)logits.data_ptr();
			int seq_len = logits.numel() / vocab_size_;

			test_data += (seq_len - 1) * vocab_size_;

			float max = -9999999.0f;
			int max_index = 0;
			for (i = 0; i < vocab_size_; i++)
			{
				if (test_data[i] > max)
				{
					max = test_data[i];
					max_index = i;
				}
			}

			printf("%d, ", max_index);

			for (int end_value : end_conditions)
			{
				if (max_index == end_value)
				{
					*output_len = token_count;
					return 0; // Exit if max_index matches any end condition
				}
			}

			output[token_count++] = max_index;

			if (token_count == buffer_size)
			{
				*output_len = buffer_size;
				return 0;
			}

			//auto past_token = torch::tensor({ max_index }, torch::kLong).to(prompt_embeddings.device());
			auto past_token = torch::tensor({ max_index }, torch::kLong).to(torch::Device(torch::kCUDA, 0));
			//auto past_token = torch::tensor({ max_index }, torch::kLong).to(torch::Device(torch::kCPU, 0));
			auto embedding_output = embed_tokens_->forward(past_token);
			embedding_output = embedding_output.reshape({ 1, 1, embed_dim_ });

			embedding_output = embedding_output.to(device_c, dtype_c); // TODO: fixme

			x = torch::cat({ x, embedding_output }, 1);
			hidden_states = x;

			//hidden_states = hidden_states.to(device_b, dtype_b);
		}


		return 0;
	}

	int generatenew(torch::Tensor prompt_embeddings, const std::vector<int>& end_conditions, unsigned int* output, unsigned int* output_len)
	{
		float temperature = 0.2f;
		int top_k = 50;
		float top_p = 0.9f;
		float repetition_penalty = 1.0f;
		int min_length = 20;

		int token_count = 0;
		kv_cache_.clear();
		torch::Tensor next_input = prompt_embeddings;
		torch::Tensor attn_mask;
		unsigned int buffer_size = *output_len;

		// Track generated tokens to apply repetition penalty
		std::vector<int> generated_tokens;

		while (true)
		{
			torch::Tensor hidden_states = forward(next_input, attn_mask);
			hidden_states = Norm(hidden_states);
			torch::Tensor logits = lm_head_(hidden_states);

			// Get the last token's logits
			logits = logits.index({ torch::indexing::Slice(), -1, torch::indexing::Slice() });
			logits = logits.to(torch::kCPU, torch::kFloat);

			// Apply repetition penalty
			if (repetition_penalty != 1.0f && !generated_tokens.empty()) {
				float* logits_data = (float*)logits.data_ptr();
				for (int prev_token : generated_tokens) {
					if (prev_token < vocab_size_) {
						logits_data[prev_token] = logits_data[prev_token] < 0 ?
							logits_data[prev_token] * repetition_penalty :
							logits_data[prev_token] / repetition_penalty;
					}
				}
			}

			// Apply temperature
			if (temperature != 1.0f) {
				logits = logits / temperature;
			}

			// Convert to probabilities
			torch::Tensor probs = torch::softmax(logits, -1);
			float* probs_data = (float*)probs.data_ptr();

			// Apply top-k filtering
			if (top_k > 0 && top_k < vocab_size_) {
				// Get indices of top-k probabilities
				auto [topk_values, topk_indices] = torch::topk(probs, top_k);
				float topk_min = topk_values[0][top_k - 1].item<float>();

				// Zero out probabilities below the top-k threshold
				for (int i = 0; i < vocab_size_; i++) {
					if (probs_data[i] < topk_min) {
						probs_data[i] = 0.0f;
					}
				}

				// Renormalize
				probs = probs / probs.sum();
				probs_data = (float*)probs.data_ptr();
			}

			// Apply top-p (nucleus) sampling
			if (top_p < 1.0f) {
				// Sort probabilities in descending order
				auto [sorted_values, sorted_indices] = torch::sort(probs, -1, true);
				float* sorted_data = (float*)sorted_values.data_ptr();

				// Calculate cumulative sum
				float cumulative = 0.0f;
				int cutoff = sorted_values.size(0);
				for (int i = 0; i < sorted_values.size(0); i++) {
					cumulative += sorted_data[i];
					if (cumulative > top_p) {
						cutoff = i + 1;
						break;
					}
				}

				// Zero out probabilities beyond the cutoff
				if (cutoff < sorted_values.size(0)) {
					for (int i = cutoff; i < sorted_values.size(0); i++) {
						int idx = sorted_indices[0][i].item<int>();
						probs_data[idx] = 0.0f;
					}

					// Renormalize
					probs = probs / probs.sum();
					probs_data = (float*)probs.data_ptr();
				}
			}

			// Sample from the probability distribution
			torch::Tensor next_token_tensor = torch::multinomial(probs, 1);
			int next_token = next_token_tensor[0][0].item<int>();

			// Suppress EOS token until minimum length is reached
			if (token_count < min_length) {
				for (int end_value : end_conditions) {
					if (next_token == end_value) {
						// Resample if EOS token is selected too early
						probs_data[end_value] = 0.0f;
						probs = probs / probs.sum();
						next_token_tensor = torch::multinomial(probs, 1);
						next_token = next_token_tensor[0][0].item<int>();
						break;
					}
				}
			}

			// Check for end conditions
			if (token_count >= min_length) {
				for (int end_value : end_conditions) {
					if (next_token == end_value) {
						*output_len = token_count;
						return 0;
					}
				}
			}

			// Store the generated token
			output[token_count++] = next_token;
			generated_tokens.push_back(next_token);

			if (token_count == buffer_size) 
			{
				*output_len = buffer_size;
				return 0;
			}

			// Prepare next input
			auto past_token = torch::tensor({ next_token }, torch::kLong).to(prompt_embeddings.device());
			auto embedding_output = embed_tokens_->forward(past_token);
			embedding_output = embedding_output.reshape({ 1, 1, embed_dim_ });
			next_input = embedding_output.to(device_c, dtype_c);
		}
	}


	int generate_mcoy(torch::Tensor prompt_embeddings, const std::vector<int>& end_conditions, unsigned int* output, unsigned int* output_len)
	{
		int i;
		int token_count = 0;
		kv_cache_.clear();
		torch::Tensor next_input = prompt_embeddings;
		torch::Tensor attn_mask;
		unsigned int buffer_size = *output_len;

		while (true)
		{
			torch::Tensor hidden_states = forward(next_input, attn_mask);
			hidden_states = Norm(hidden_states);
			torch::Tensor logits = lm_head_(hidden_states);


			logits = logits.to(torch::kCPU, torch::kFloat);


			float* test_data;
			test_data = (float*)logits.data_ptr();
			int seq_len = logits.numel() / vocab_size_;

			test_data += (seq_len - 1) * vocab_size_;

			float max = -9999999.0f;
			int max_index = 0;
			for (i = 0; i < vocab_size_; i++)
			{
				if (test_data[i] > max)
				{
					max = test_data[i];
					max_index = i;
				}
			}

			//printf("%d, ", max_index);
			for (int end_value : end_conditions)
			{
				if (max_index == end_value)
				{
					*output_len = token_count;
					return 0; // Exit if max_index matches any end condition
				}
			}

			output[token_count++] = max_index;

			if (token_count == buffer_size)
			{
				*output_len = buffer_size;
				return 0;
			}
			auto past_token = torch::tensor({ max_index }, torch::kLong).to(prompt_embeddings.device());
			auto embedding_output = embed_tokens_->forward(past_token);
			embedding_output = embedding_output.reshape({ 1, 1, embed_dim_ });

			next_input = embedding_output.to(device_c, dtype_c); // TODO: fixme
		}
	}

	//generate_temp_topk
	int g_top_k = 5;
	float g_temperature = 0.2;
	int generate(torch::Tensor prompt_embeddings, const std::vector<int>& end_conditions, unsigned int* output, unsigned int* output_len)
	{
		int i;
		int token_count = 0;
		kv_cache_.clear();
		torch::Tensor next_input = prompt_embeddings;
		torch::Tensor attn_mask;
		unsigned int buffer_size = *output_len;

		float temperature = 0.2f;
		int top_k = 20;

		temperature = g_temperature;
		top_k = g_top_k;

		while (true)
		{
			torch::Tensor hidden_states = forward(next_input, attn_mask);
			hidden_states = Norm(hidden_states);
			torch::Tensor logits = lm_head_(hidden_states);


			logits = logits.to(torch::kCPU, torch::kFloat);

			//std::cout << logits.sizes() << "\n";

			int seq_len = logits.numel() / vocab_size_;

			//--------------------------------------------------------------------
			/*
			auto last_row = logits[0][seq_len - 1];        // shape: [vocab_size_]
			last_row = torch::softmax(last_row / temperature, -1);
			auto idx = torch::multinomial(last_row, 1, true);

			int max_index = idx.item<int>();
			*/
			//--------------------------------------------------------------------
			
			// --- TOP-K + temperature sampling (minimal change) ---
			auto last_row_logits = logits[0][seq_len - 1]; // shape: [vocab_size_]

			int k = top_k > 0 ? std::min(top_k, (int)last_row_logits.size(0)) : 0;
			int max_index;

			if (k > 0 && k < (int)last_row_logits.size(0))
			{
				// get top-k logits and their original indices
				auto topk = torch::topk(last_row_logits, k, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
				auto topk_vals = std::get<0>(topk);
				auto topk_idx = std::get<1>(topk);

				// softmax over the top-k logits with temperature
				auto probs = torch::softmax(topk_vals / temperature, /*dim=*/-1);
				auto pick_in_topk = torch::multinomial(probs, 1, /*replacement=*/true).item<int>();

				max_index = topk_idx[pick_in_topk].item<int>();
			}
			else
			{
				// original behavior: softmax over full vocab with temperature
				auto probs_full = torch::softmax(last_row_logits / temperature, /*dim=*/-1);
				max_index = torch::multinomial(probs_full, 1, /*replacement=*/true).item<int>();
			}
			// -----------------------------------------------------

			//printf("%d, ", max_index);
			for (int end_value : end_conditions)
			{
				if (max_index == end_value)
				{
					*output_len = token_count;
					return 0; // Exit if max_index matches any end condition
				}
			}

			output[token_count++] = max_index;

			if (token_count == buffer_size)
			{
				*output_len = buffer_size;
				return 0;
			}
			
			auto past_token = torch::tensor({ max_index }, torch::kLong).to(prompt_embeddings.device());
			auto embedding_output = embed_tokens_->forward(past_token);
			embedding_output = embedding_output.reshape({ 1, 1, embed_dim_ });

			next_input = embedding_output.to(device_c, dtype_c); // TODO: fixme
		}
	}


	torch::Tensor embed_tokens(torch::Tensor x)
	{
		return embed_tokens_->forward(x);
	}


	void to(const torch::Device device, bool non_blocking = false)
	{
		int i;

		embed_tokens_->to(device);
		lm_head_->to(device);

		norm_weight_ = norm_weight_.to(device);

		for (i = 0; i < num_levels_; i++)
		{
			attn_block[i]->to(device);
		}

	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		int i;

		embed_tokens_->to(dtype);
		lm_head_->to(dtype);

		norm_weight_ = norm_weight_.to(dtype);

		for (i = 0; i < num_levels_; i++)
		{
			attn_block[i]->to(dtype);
		}
	}

	void train(bool on)
	{
		int i;

		embed_tokens_->train(on);
		lm_head_->train(on);

		for (i = 0; i < num_levels_; i++)
		{
			attn_block[i]->train(on);
		}

		torch::nn::Module::train(on);
	}

private:
	std::shared_ptr<LLaMABlock>* attn_block;
	torch::nn::Embedding embed_tokens_{ nullptr };
	float eps_;
	torch::Tensor norm_weight_;
	int num_levels_;
	int vocab_size_;
	int embed_dim_;

	torch::nn::Linear lm_head_{ nullptr };
	feature_cache kv_cache_;
};

