#ifndef  PYTHON_TOKENIZER_H
#define PYTHON_TOKENIZER_H


class PythonTokenizer
{
public:
	PythonTokenizer() {}
	~PythonTokenizer() {}

	bool Init(const char* tokenizer_name, int max_length);
	int Encode(const char* text, unsigned int* encoded_text, unsigned int* encoded_text_len);
	int Decode(unsigned int* encoded_text, unsigned int encoded_text_len, wchar_t* decoded_text, unsigned int* decoded_text_len);
	int Decode(unsigned int* encoded_text, unsigned int encoded_text_len, char* decoded_text, unsigned int* decoded_text_len);
	unsigned int GetVocabularySize();
	int GetBOSTokenId();
	int GetEOSTokenId();
	int GetPADTokenId();
	int GetUNKTokenId();
	int GetSEPTokenId();

private:
	PyObject* pEncodeFn_;
	PyObject* pDecodeFn_;
	PyObject* pVocabSizeFn_;
	PyObject* pBOSFn_;
	PyObject* pEOSFn_;
	PyObject* pPADFn_;
	PyObject* pUNKFn_;
	PyObject* pSEPFn_;
	uint16_t max_length_;
};



void* InitializePythonTokenizer(const char* tokenizer_name, int max_seq_len);
void FreePythonTokenizer(void* tokenizer);
int PythonTokenizerEncode(void* tokenizer, const char* text, unsigned int* encoded_text, unsigned int* encoded_text_len);
int PythonTokenizerDecode(void* tokenizer, unsigned int* encoded_text, unsigned int encoded_text_len, wchar_t* decoded_text, unsigned int* decoded_text_len);
int PythonTokenizerDecode(void* tokenizer, unsigned int* encoded_text, unsigned int encoded_text_len, char* decoded_text, unsigned int* decoded_text_len);
unsigned int GetPythonTokenizerVocabularySize(void* tokenizer);
int GetPythonTokenizerBOSTokenId(void* tokenizer);
int GetPythonTokenizerEOSTokenId(void* tokenizer);
int GetPythonTokenizerPADTokenId(void* tokenizer);
int GetPythonTokenizerUNKTokenId(void* tokenizer);
int GetPythonTokenizerSEPTokenId(void* tokenizer);

#endif // ! PYTHON_TOKENIZER_H

