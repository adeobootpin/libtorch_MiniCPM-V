// Build: cl /std:c++17 SimpleCleanup.cpp /link Winhttp.lib
#include <windows.h>
#include <winhttp.h>
#include <string>
#include <iostream>


#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <set>
#include "rapidjson/document.h"
#include "rapidjson/prettywriter.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/filewritestream.h"



#pragma comment(lib, "winhttp.lib")

static std::string JsonEscape(const std::string& s) {
	std::string o; o.reserve(s.size() + 16);
	for (char c : s) {
		switch (c) {
		case '\"': o += "\\\""; break; case '\\': o += "\\\\"; break;
		case '\n': o += "\\n"; break; case '\r': break; case '\t': o += "\\t"; break;
		default: o += c;
		}
	}
	return o;
}

static std::string HttpPostJson(const std::string& body, const std::string& apiKey) {
	HINTERNET hS = WinHttpOpen(L"Cleanup/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
		WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
	if (!hS) throw std::runtime_error("WinHttpOpen");

	DWORD tls = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
	WinHttpSetOption(hS, WINHTTP_OPTION_SECURE_PROTOCOLS, &tls, sizeof(tls));

	HINTERNET hC = WinHttpConnect(hS, L"api.openai.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
	HINTERNET hR = WinHttpOpenRequest(hC, L"POST", L"/v1/chat/completions", nullptr,
		WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
		WINHTTP_FLAG_SECURE);

	std::wstring hdr = L"Content-Type: application/json\r\nAuthorization: Bearer ";
	hdr += std::wstring(apiKey.begin(), apiKey.end()) + L"\r\n";

	BOOL ok = WinHttpSendRequest(hR, hdr.c_str(), (DWORD)-1,
		(LPVOID)body.data(), (DWORD)body.size(),
		(DWORD)body.size(), 0);
	if (!ok) throw std::runtime_error("SendRequest");

	WinHttpReceiveResponse(hR, nullptr);

	std::string resp; DWORD sz = 0;
	do {
		if (!WinHttpQueryDataAvailable(hR, &sz) || sz == 0) break;
		std::string buf(sz, '\0'); DWORD got = 0;
		if (!WinHttpReadData(hR, &buf[0], sz, &got) || got == 0) break;
		buf.resize(got); resp += buf;
	} while (sz > 0);

	WinHttpCloseHandle(hR); WinHttpCloseHandle(hC); WinHttpCloseHandle(hS);
	return resp;
}

// Minimal extractor for choices[0].message.content (first content after "message")
static std::string ExtractAssistantContent(const std::string& json) {
	const std::string msgKey = "\"message\"";
	const std::string contentKey = "\"content\":\"";
	size_t m = json.find(msgKey);
	if (m == std::string::npos) m = 0;
	size_t c = json.find(contentKey, m);
	if (c == std::string::npos) return {};
	c += contentKey.size();
	std::string raw; raw.reserve(256);
	bool esc = false;
	for (size_t i = c; i < json.size(); ++i) {
		char ch = json[i];
		if (esc) { raw.push_back(ch); esc = false; continue; }
		if (ch == '\\') { esc = true; continue; }
		if (ch == '"') break;
		raw.push_back(ch);
	}
	// unescape minimal
	std::string out; out.reserve(raw.size());
	for (size_t i = 0; i < raw.size(); ++i) {
		char ch = raw[i];
		if (ch == '\\' && i + 1 < raw.size()) {
			char n = raw[++i];
			switch (n) {
			case 'n': out += '\n'; break; case 't': out += '\t'; break;
			case 'r': out += '\r'; break; case '\\': out += '\\'; break; case '"': out += '"'; break; default: out += n;
			}
		}
		else out += ch;
	}
	return out;
}

int summarize(char* raw_response, char* summary, uint32_t summary_buffer_size)
{
	try {
		std::string apiKey = "YOUR_OPENAI_API_KEY"; // <-- replace

		// Cleanup instruction as system; raw description as user
		std::string sys =
			"Rewrite the user's text as a concise answer about a VIDEO (not a static image). "
			"Focus on what is happening in the video like events and activities. "
			"Output one or two short factual sentences.";

		std::string raw = raw_response;
		/*
			"In the video, a person is seen interacting with a window on the side of a building. "
			"The individual appears to be either entering or leaving the building through the window, which is open. "
			"The setting is urban, indicated by the cobblestone pavement and the style of the building. "
			"The person's attire suggests it might be cold, etc.";

		std::string rawxx = "A girl in a green top drinking from a bottle.";
		*/

		// Chat Completions: simple shape; returns choices[0].message.content
		std::string body =
			"{"
			"\"model\":\"gpt-4o-mini\","
			"\"messages\":["
			"{ \"role\":\"system\", \"content\":\"" + JsonEscape(sys) + "\" },"
			"{ \"role\":\"user\",   \"content\":\"" + JsonEscape(raw) + "\" }"
			"],"
			"\"max_tokens\":120"
			"}";

		std::string resp = HttpPostJson(body, apiKey);
		//std::cerr << resp << "\n";


		rapidjson::Document doc;
		if (doc.Parse(resp.c_str()).HasParseError())
		{
			std::cerr << "Error parsing JSON." << std::endl;
			return 1;
		}

		// choices[0].message.content  (string)
		if (doc.HasMember("choices") && doc["choices"].IsArray() && !doc["choices"].Empty()) {
			const rapidjson::Value& choice0 = doc["choices"][0];
			if (choice0.IsObject() && choice0.HasMember("message") && choice0["message"].IsObject()) {
				const rapidjson::Value& msg = choice0["message"];
				if (msg.HasMember("content") && msg["content"].IsString()) {
					const char* text = msg["content"].GetString();
					strcpy_s(summary, summary_buffer_size, text);
					//std::puts(text);  // C-string
					return 0;
				}
			}
		}

		std::string cleaned = ExtractAssistantContent(resp);

		if (cleaned.empty()) {
			std::cerr << "[Parse error] Could not find choices[0].message.content.\nFull JSON:\n"
				<< resp << "\n";
			return 1;
		}
		// Print as C string
		std::cout << cleaned.c_str() << "\n";
	}
	catch (const std::exception& e) 
	{
		std::cerr << "Error: " << e.what() << "\n";
		return 1;
	}
	return 0;
}
