
//float *pos_embed = new float[70 * 70 * 4096];
//get_2d_sincos_pos_embed(pos_embed, 4096, 70, 70);

void get_2d_sincos_pos_embed(float* pos_embed, int embed_dim, int image_h, int image_w);

class resampler : public torch::nn::Cloneable<resampler>
{
public:
	resampler(int max_size, torch::Device device, torch::Dtype dtype)
	{
		int pos_embed_dim = 4096;
		int hidden_dim = 1152;
		int num_queries = 96;
		int ret;

		/*
		pos_embed_ = torch::empty({ max_size, max_size,  pos_embed_dim });
		//ret = LoadPretrainedWeights("pos_embed.bin", pos_embed_.contiguous().data_ptr(), pos_embed_.numel() * sizeof(float));
		get_2d_sincos_pos_embed((float*)pos_embed_.contiguous().data_ptr(), pos_embed_dim, max_size, max_size);
		register_buffer("pod_embed", pos_embed_);
		pos_embed_ = pos_embed_.to(device, dtype);
		pos_embed_ = pos_embed_.to(dtype);
		*/

		auto pos_embed = torch::empty({ max_size, max_size,  pos_embed_dim });
		get_2d_sincos_pos_embed((float*)pos_embed.contiguous().data_ptr(), pos_embed_dim, max_size, max_size);
		pos_embed = pos_embed.to(device, dtype);
		pos_embed_ = register_buffer("pod_embed", pos_embed);


		auto opts = torch::TensorOptions().dtype(dtype).device(device);
		query_ = register_parameter("query", torch::empty({ num_queries, pos_embed_dim }, opts));

		in_proj_weight_ = register_parameter("attn-in_proj_weight", torch::empty({ 3 * pos_embed_dim, pos_embed_dim }, opts));
		in_proj_bias_ = register_parameter("attn-in_proj_bias", torch::empty({ 3 * pos_embed_dim }, opts));
		proj_ = register_parameter("proj", torch::zeros({ pos_embed_dim, pos_embed_dim }, opts));


		auto kv_proj = torch::nn::Linear(torch::nn::LinearOptions(hidden_dim, pos_embed_dim).bias(false));
		kv_proj->to(device, dtype);
		kv_proj_ = register_module("kv_proj", kv_proj);

		auto ln_kv = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ pos_embed_dim }).elementwise_affine(true).eps(1e-06));
		ln_kv->to(device, dtype);
		ln_kv_ = register_module("ln_kv", ln_kv);

		auto ln_q = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ pos_embed_dim }).elementwise_affine(true).eps(1e-06));
		ln_q->to(device, dtype);
		ln_q_ = register_module("ln_q", ln_q);

		auto out_proj = torch::nn::Linear(torch::nn::LinearOptions(pos_embed_dim, pos_embed_dim).bias(true));
		out_proj->to(device, dtype);
		out_proj_ = register_module("attn-out_proj", out_proj);

		auto ln_post = torch::nn::LayerNorm(torch::nn::LayerNormOptions({ pos_embed_dim }).elementwise_affine(true).eps(1e-06));
		ln_post->to(device, dtype);
		ln_post_ = register_module("ln_post", ln_post);


		num_heads_ = 32;
		dropout_ = 0.0f;
	}

	~resampler() {}

	void reset() {};

	torch::Tensor attn(torch::Tensor query, torch::Tensor key, torch::Tensor value, torch::Tensor key_padding_mask)
	{
		int tgt_len;
		int bsz;
		int embed_dim;
		int src_len;
		int head_dim;
		torch::Tensor attn_mask;


		//key_padding_mask = key_padding_mask.to(torch::kFloat32); // actual code call key_padding_mask = F._canonical_mask, this should do for now
		key_padding_mask = key_padding_mask.to(query.dtype()); // actual code call key_padding_mask = F._canonical_mask, this should do for now

		tgt_len = query.sizes()[0];
		bsz = query.sizes()[1];
		embed_dim = query.sizes()[2];

		src_len = key.sizes()[0];

		head_dim = embed_dim / num_heads_;

		assert(head_dim * num_heads_ == embed_dim);

		std::vector<torch::Tensor> chunks = in_proj_weight_.chunk(3, 0);
		auto w_q = chunks[0];
		auto w_k = chunks[1];
		auto w_v = chunks[2];


		std::vector<torch::Tensor> chunks2 = in_proj_bias_.chunk(3, 0);
		auto b_q = chunks2[0];
		auto b_k = chunks2[1];
		auto b_v = chunks2[2];

		auto q = torch::matmul(query, w_q.t()) + b_q;
		auto k = torch::matmul(key, w_k.t()) + b_k;
		auto v = torch::matmul(value, w_v.t()) + b_v;


		q = q.view({ tgt_len, bsz * num_heads_, head_dim }).transpose(0, 1);
		k = k.view({ k.sizes()[0], bsz * num_heads_, head_dim }).transpose(0, 1);
		v = v.view({ v.sizes()[0], bsz * num_heads_, head_dim }).transpose(0, 1);

		src_len = k.sizes()[1];


		key_padding_mask = key_padding_mask.view({ bsz, 1, 1, src_len }).expand({ bsz, num_heads_, 1, src_len }).reshape({ bsz * num_heads_, 1, src_len });

		//int ret = Compare(key_padding_mask.to(torch::kFloat32), "f:\\shared\\minicpm-v_wts\\debug.bin", 0.001f);


		attn_mask = key_padding_mask;


		int B = q.sizes()[0];
		int Nt = q.sizes()[1];
		int E = q.sizes()[2];

		auto q_scaled = q / sqrt(E);



		auto attn_output_weights = torch::baddbmm(attn_mask, q_scaled, k.transpose(-2, -1));
		attn_output_weights = torch::softmax(attn_output_weights, -1);
		attn_output_weights = torch::dropout(attn_output_weights, dropout_, is_training());

		auto attn_output = torch::bmm(attn_output_weights, v);
		attn_output = attn_output.transpose(0, 1).contiguous().view({ tgt_len * bsz, embed_dim });
		attn_output = out_proj_(attn_output);

		attn_output = attn_output.view({ tgt_len, bsz, attn_output.sizes()[1] });

		//attn_output_weights = attn_output_weights.view({ bsz, num_heads_, tgt_len, src_len });
		//attn_output_weights = attn_output_weights.mean(1);

		return attn_output;
	}


	torch::Tensor forward(torch::Tensor x, torch::Tensor tgt_sizes)
	{
		torch::Tensor patch_len;
		int bs;
		int i;

		bs = tgt_sizes.sizes()[0];

		patch_len = tgt_sizes.index({ torch::indexing::Slice(), 0 }) * tgt_sizes.index({ torch::indexing::Slice(), 1 });

		//self._adjust_pos_cache(tgt_sizes, device=device) //*Note*: some stuff may be required here for non uniform image sizes

		torch::Tensor max_patch_len = torch::max(patch_len);
		torch::Tensor key_padding_mask = torch::zeros({ bs, max_patch_len.item<int64_t>() }, torch::kBool);

		std::vector<torch::Tensor> pos_embed;

		for (i = 0; i < bs; i++)
		{
			int64_t tgt_h = tgt_sizes[i][0].item<int64_t>();
			int64_t tgt_w = tgt_sizes[i][1].item<int64_t>();

			auto sliced_pos_embed = pos_embed_.index({ torch::indexing::Slice(0, tgt_h), torch::indexing::Slice(0, tgt_w), torch::indexing::Slice() }).reshape({ tgt_h * tgt_w, -1 });

			pos_embed.push_back(sliced_pos_embed);
			key_padding_mask.index({ i, torch::indexing::Slice(patch_len[i].item<int64_t>(), torch::indexing::None) }) = true;
		}


		auto padded_pos_embed = torch::nn::utils::rnn::pad_sequence(pos_embed, /*batch_first=*/true, /*padding_value=*/0.0);
		padded_pos_embed = padded_pos_embed.permute({ 1, 0, 2 });
		padded_pos_embed = padded_pos_embed.to(x.dtype());

		x = kv_proj_(x);
		x = ln_kv_(x).permute({ 1, 0, 2 });

		torch::Tensor q = ln_q_(query_);

		torch::Tensor query_unsqueezed = q.unsqueeze(1);
		query_unsqueezed = query_unsqueezed.repeat({ 1, bs, 1 });

		key_padding_mask = key_padding_mask.to(x.device());
		key_padding_mask = key_padding_mask.to(x.dtype());

		torch::Tensor out = attn(query_unsqueezed, x + padded_pos_embed, x, key_padding_mask);

		x = out.permute({ 1, 0, 2 });
		x = ln_post_(x);

		x = x.matmul(proj_);

		return x;
	}


	void to(const torch::Device device, bool non_blocking = false)
	{
		ln_q_->to(device);
		ln_kv_->to(device);
		ln_post_->to(device);
		kv_proj_->to(device);
		out_proj_->to(device);

		//in_proj_weight_ = in_proj_weight_.to(device);
		//in_proj_bias_ = in_proj_bias_.to(device);
		//pos_embed_ = pos_embed_.to(device);
		//query_ = query_.to(device);
		//proj_ = proj_.to(device);
	}

	void to(torch::Dtype dtype, bool non_blocking = false)
	{
		ln_q_->to(dtype);
		ln_kv_->to(dtype);
		ln_post_->to(dtype);
		kv_proj_->to(dtype);
		out_proj_->to(dtype);

		in_proj_weight_ = in_proj_weight_.to(dtype);
		in_proj_bias_ = in_proj_bias_.to(dtype);
		pos_embed_ = pos_embed_.to(dtype);
		query_ = query_.to(dtype);
		proj_ = proj_.to(dtype);
	}


	void train(bool on)
	{
		ln_q_->train(on);
		ln_kv_->train(on);
		ln_post_->train(on);
		kv_proj_->train(on);
		out_proj_->train(on);

		torch::nn::Module::train(on);
	}

private:
	torch::nn::LayerNorm ln_q_{ nullptr };
	torch::nn::LayerNorm ln_kv_{ nullptr };
	torch::nn::LayerNorm ln_post_{ nullptr };
	torch::nn::Linear kv_proj_{ nullptr };
	torch::nn::Linear out_proj_{ nullptr };

	torch::Tensor in_proj_weight_;
	torch::Tensor in_proj_bias_;
	torch::Tensor pos_embed_;
	torch::Tensor query_;
	torch::Tensor proj_;

	int num_heads_;
	float dropout_;

	/*
	(kv_proj): Linear(in_features=1152, out_features=4096, bias=False)
	(attn): MultiheadAttention(
	  (out_proj): Linear(in_features=4096, out_features=4096, bias=True)
	)
	(ln_q): LayerNorm((4096,), eps=1e-06, elementwise_affine=True)
	(ln_kv): LayerNorm((4096,), eps=1e-06, elementwise_affine=True)
	(ln_post): LayerNorm((4096,), eps=1e-06, elementwise_affine=True)
	*/
};
