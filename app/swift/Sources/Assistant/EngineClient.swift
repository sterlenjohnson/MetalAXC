import Foundation

/// Talks to the Rust `assistant-core` engine over localhost HTTP.
/// The engine proxies to the on-device llama.cpp server and streams tokens
/// back as Server-Sent Events.
final class EngineClient {
    static let shared = EngineClient()

    private let engineBase = URL(string: "http://127.0.0.1:7878")!
    private let readyURL = URL(string: "http://127.0.0.1:7878/ready")!

    private init() {}

    /// Polls the engine's /ready endpoint (200 = model loaded) until ready.
    func waitUntilReady(timeout: TimeInterval = 150, completion: @escaping (Bool) -> Void) {
        let start = Date()
        func poll() {
            var req = URLRequest(url: readyURL, timeoutInterval: 2)
            req.cachePolicy = .reloadIgnoringLocalCacheData
            let task = URLSession.shared.dataTask(with: req) { _, resp, _ in
                if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                    completion(true)
                    return
                }
                if Date().timeIntervalSince(start) > timeout {
                    completion(false)
                    return
                }
                DispatchQueue.global().asyncAfter(deadline: .now() + 1) { poll() }
            }
            task.resume()
        }
        poll()
    }

    /// Streams a chat completion. If the message asks for live data (see
    /// `needsWebSearch`), it first runs the native search pipeline
    /// (local SearXNG → public instance → DuckDuckGo, or Open-Meteo for weather)
    /// and injects the results into the prompt before streaming.
    /// - Parameter allowSearch: when false, the message is sent to the model as-is
    ///   and the search heuristic is skipped. The search pipeline re-enters this
    ///   method with the retrieved context folded into the prompt, and that prompt
    ///   still quotes the user's query — so leaving this on would re-trigger the
    ///   same heuristic and search forever. Every call from the search path must
    ///   pass false.
    func streamChat(message: String,
                    system: String? = nil,
                    maxTokens: Int = 400,
                    history: [[String: String]] = [],
                    allowSearch: Bool = true,
                    onToken: @escaping (String) -> Void,
                    onDone: @escaping (String) -> Void) {
        if allowSearch && Self.needsWebSearch(message) {
            searchAndChat(query: message, onToken: onToken, onDone: onDone)
            return
        }
        // Regular chat
        var req = URLRequest(url: engineBase.appendingPathComponent("chat"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload: [String: Any] = [
            "message": message,
            "system": system ?? "",
            "max_tokens": maxTokens,
            "history": history,
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)

        let delegate = SSEDelegate(onToken: onToken, onDone: onDone)
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 60
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        delegate.session = session
        let task = session.dataTask(with: req)
        task.resume()
    }

    // MARK: - Search intent
    // Deliberately narrow. This app's premise is on-device and private, so a
    // false positive here ships the user's prompt to a third-party search engine.
    // Only two things justify that: an explicit request to search, or a question
    // about the live present that a static local model cannot answer. Generic
    // openers ("what is the ...", "who is ...") are NOT triggers — they match
    // ordinary offline questions far more often than live ones.
    static func needsWebSearch(_ message: String) -> Bool {
        let lower = message.lowercased()
        // Explicit user request to go online.
        let explicit = ["search for ", "search the web", "look up ", "google ", "web search"]
        if explicit.contains(where: { lower.contains($0) }) { return true }
        // Live/perishable data a local model genuinely cannot know.
        let live = ["weather", "forecast", "price of ", "stock price", "exchange rate",
                    "latest news", "today's news", "who won ", "score of "]
        return live.contains(where: { lower.contains($0) })
    }

    // MARK: - Native Search (no Docker required)
    // Prefers a local SearXNG on :9090 if you run one (docker/podman), but works
    // fully natively via Open-Meteo for weather and DuckDuckGo HTML for general.
    func searchAndChat(query: String,
                       onToken: @escaping (String) -> Void,
                       onDone: @escaping (String) -> Void) {
        let lower = query.lowercased()
        if lower.contains("weather") {
            fetchWeatherAndChat(query: query, onToken: onToken, onDone: onDone)
            return
        }
        // General web search — try local SearXNG, then remote, then DuckDuckGo HTML fallback
        trySearXNG(query: query, attempt: 0, onToken: onToken, onDone: onDone)
    }

    private func trySearXNG(query: String, attempt: Int, onToken: @escaping (String) -> Void, onDone: @escaping (String) -> Void) {
        // 0 = local docker/podman searxng, 1 = public instance, 2 = DuckDuckGo HTML
        let endpoints: [(String, TimeInterval)] = [
            ("http://127.0.0.1:9090/search?q=", 4),
            ("https://search.bus-hit.me/search?q=", 6),
        ]
        if attempt < endpoints.count {
            let (base, timeout) = endpoints[attempt]
            let q = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? query
            let urlStr = base + q + "&format=json&categories=general"
            guard let url = URL(string: urlStr) else {
                trySearXNG(query: query, attempt: attempt + 1, onToken: onToken, onDone: onDone); return
            }
            var req = URLRequest(url: url, timeoutInterval: timeout)
            req.setValue("application/json", forHTTPHeaderField: "Accept")
            URLSession.shared.dataTask(with: req) { [weak self] data, resp, _ in
                var ctx = ""
                if let data = data,
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let results = obj["results"] as? [[String: Any]], !results.isEmpty {
                    for (i, r) in results.prefix(5).enumerated() {
                        let title = r["title"] as? String ?? ""
                        let content = r["content"] as? String ?? r["url"] as? String ?? ""
                        let u = r["url"] as? String ?? ""
                        if !content.isEmpty {
                            ctx += "[\(i+1)] \(title): \(content.prefix(220)) (\(u))\n"
                        }
                    }
                }
                if !ctx.trimmingCharacters(in: .whitespaces).isEmpty {
                    let msg = "Web search results for \"\(query)\":\n\(ctx)\n\nUsing the results above, answer: \(query). Be concise, cite sources as [1] [2] when useful."
                    DispatchQueue.main.async { self?.streamChat(message: msg, maxTokens: 700, allowSearch: false, onToken: onToken, onDone: onDone) }
                } else {
                    // empty — try next endpoint
                    self?.trySearXNG(query: query, attempt: attempt + 1, onToken: onToken, onDone: onDone)
                }
            }.resume()
        } else {
            // Last fallback — DuckDuckGo HTML scrape (no SearXNG needed at all)
            fetchDuckHTML(query: query, onToken: onToken, onDone: onDone)
        }
    }

    private func fetchDuckHTML(query: String, onToken: @escaping (String) -> Void, onDone: @escaping (String) -> Void) {
        let q = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? query
        guard let url = URL(string: "https://html.duckduckgo.com/html/?q=\(q)") else {
            DispatchQueue.main.async { self.streamChat(message: query, maxTokens: 600, allowSearch: false, onToken: onToken, onDone: onDone) }; return
        }
        var req = URLRequest(url: url, timeoutInterval: 7)
        req.setValue("text/html", forHTTPHeaderField: "Accept")
        req.setValue("Mozilla/5.0", forHTTPHeaderField: "User-Agent")
        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            var ctx = ""
            if let data = data, let html = String(data: data, encoding: .utf8) {
                // very light regex parse — results are in <a class="result__a"> and <a class="result__snippet">
                let titlePat = try? NSRegularExpression(pattern: "class=\"result__a\"[^>]*>(.*?)</a>", options: .dotMatchesLineSeparators)
                let snippetPat = try? NSRegularExpression(pattern: "class=\"result__snippet\"[^>]*>(.*?)</a>", options: .dotMatchesLineSeparators)
                let ns = html as NSString
                let titles = titlePat?.matches(in: html, range: NSRange(location: 0, length: ns.length)).prefix(5).map { ns.substring(with: $0.range(at: 1)).replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression).trimmingCharacters(in: .whitespacesAndNewlines) } ?? []
                let snippets = snippetPat?.matches(in: html, range: NSRange(location: 0, length: ns.length)).prefix(5).map { ns.substring(with: $0.range(at: 1)).replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression).trimmingCharacters(in: .whitespacesAndNewlines) } ?? []
                for i in 0..<min(titles.count, snippets.count) {
                    if !snippets[i].isEmpty { ctx += "[\(i+1)] \(titles[i]): \(snippets[i].prefix(200))\n" }
                }
            }
            let msg: String
            if ctx.isEmpty { msg = query }
            else { msg = "Web results for \"\(query)\":\n\(ctx)\n\nAnswer: \(query). Be concise, cite as [1] [2] when useful." }
            DispatchQueue.main.async { self?.streamChat(message: msg, maxTokens: 700, allowSearch: false, onToken: onToken, onDone: onDone) }
        }.resume()
    }

    private func fetchWeatherAndChat(query: String, onToken: @escaping (String) -> Void, onDone: @escaping (String) -> Void) {
        let loc = extractLocation(from: query) ?? "Berlin"
        let qLoc = loc.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? loc
        let geoURL = "https://geocoding-api.open-meteo.com/v1/search?name=\(qLoc)&count=1&language=en&format=json"
        guard let url = URL(string: geoURL) else {
            DispatchQueue.main.async { self.streamChat(message: query, maxTokens: 600, allowSearch: false, onToken: onToken, onDone: onDone) }; return
        }
        URLSession.shared.dataTask(with: URLRequest(url: url, timeoutInterval: 6)) { [weak self] data, _, _ in
            guard let self else { return }
            var lat: Double?, lon: Double?, place: String?
            if let data = data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let results = obj["results"] as? [[String: Any]],
               let first = results.first {
                lat = first["latitude"] as? Double
                lon = first["longitude"] as? Double
                place = (first["name"] as? String)
            }
            guard let la = lat, let lo = lon else {
                // geocode failed — fall back to generic search path
                self.trySearXNG(query: query, attempt: 0, onToken: onToken, onDone: onDone); return
            }
            let fURLStr = "https://api.open-meteo.com/v1/forecast?latitude=\(la)&longitude=\(lo)&current_weather=true&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto&forecast_days=3"
            guard let fURL = URL(string: fURLStr) else {
                DispatchQueue.main.async { self.streamChat(message: query, maxTokens: 600, allowSearch: false, onToken: onToken, onDone: onDone) }; return
            }
            URLSession.shared.dataTask(with: URLRequest(url: fURL, timeoutInterval: 6)) { [weak self] fdata, _, _ in
                var weatherCtx = "Location: \(place ?? loc) (\(la), \(lo))\n"
                if let fdata = fdata,
                   let fobj = try? JSONSerialization.jsonObject(with: fdata) as? [String: Any],
                   let cur = fobj["current_weather"] as? [String: Any] {
                    let t = cur["temperature"] as? Double ?? 0
                    let w = cur["windspeed"] as? Double ?? 0
                    let code = cur["weathercode"] as? Int ?? 0
                    let time = cur["time"] as? String ?? ""
                    weatherCtx += "Current: \(t)°C, wind \(w) km/h, WMO code \(code) at \(time).\n"
                    if let daily = fobj["daily"] as? [String: Any],
                       let dates = daily["time"] as? [String],
                       let tmax = daily["temperature_2m_max"] as? [Double],
                       let tmin = daily["temperature_2m_min"] as? [Double] {
                        for i in 0..<min(3, dates.count) {
                            weatherCtx += "\(dates[i]): \(tmin[i])–\(tmax[i])°C\n"
                        }
                    }
                } else {
                    weatherCtx += "(forecast unavailable)\n"
                }
                let msg = "Live weather data for \"\(loc)\":\n\(weatherCtx)\n\nUser asks: \(query)\nAnswer concisely using the data above. Mention temperature and conditions. This is live on-device weather data."
                DispatchQueue.main.async { self?.streamChat(message: msg, maxTokens: 700, allowSearch: false, onToken: onToken, onDone: onDone) }
            }.resume()
        }.resume()
    }

    private func extractLocation(from query: String) -> String? {
        let lower = query.lowercased()
        // patterns like "weather in Berlin", "weather Berlin"
        let patterns = [
            "weather\\s+in\\s+([a-zA-Z\\s]{2,30})",
            "weather\\s+for\\s+([a-zA-Z\\s]{2,30})",
            "weather\\s+([a-zA-Z\\s]{2,30})",
        ]
        for pat in patterns {
            if let regex = try? NSRegularExpression(pattern: pat, options: .caseInsensitive),
               let m = regex.firstMatch(in: query, range: NSRange(location: 0, length: (query as NSString).length)),
               m.numberOfRanges > 1 {
                let r = m.range(at: 1)
                let s = (query as NSString).substring(with: r).trimmingCharacters(in: .whitespacesAndNewlines)
                    .replacingOccurrences(of: "?", with: "").replacingOccurrences(of: ".", with: "")
                    .trimmingCharacters(in: .whitespaces)
                // take first 2 words max (city names like "New York")
                let words = s.split(separator: " ").prefix(2).joined(separator: " ")
                if !words.isEmpty { return words }
            }
        }
        // fallback: last capitalized word
        _ = lower // use raw
        let cleaned = query.replacingOccurrences(of: "weather", with: "", options: .caseInsensitive).trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = cleaned.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { $0.count > 2 }
        return parts.first
    }

    /// Synchronous transform used by the Services provider. Blocks until the
    /// model answers; callbacks run on a background queue so it won't deadlock
    /// when invoked from the main thread. The result is written to the pasteboard
    /// *before* the service method returns.
    func completeSync(message: String, system: String? = nil, maxTokens: Int = 512) -> String {
        let sem = DispatchSemaphore(value: 0)
        var result = ""
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 60
        let delegate = SSEDelegate(onToken: { _ in }, onDone: { full in
            result = full
            sem.signal()
        })
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: OperationQueue())
        delegate.session = session
        var req = URLRequest(url: engineBase.appendingPathComponent("chat"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: [
            "message": message,
            "system": system ?? "",
            "max_tokens": maxTokens,
        ])
        let task = session.dataTask(with: req)
        task.resume()
        sem.wait()
        return result
    }
}

final class SSEDelegate: NSObject, URLSessionDataDelegate {
    private let onToken: (String) -> Void
    private let onDone: (String) -> Void
    private var buffer = ""
    private var full = ""
    var session: URLSession?

    init(onToken: @escaping (String) -> Void, onDone: @escaping (String) -> Void) {
        self.onToken = onToken
        self.onDone = onDone
    }

    func urlSession(_ session: URLSession,
                    dataTask: URLSessionDataTask,
                    didReceive data: Data) {
        guard let str = String(data: data, encoding: .utf8) else { return }
        buffer += str
        while let range = buffer.range(of: "\n") {
            let line = String(buffer[..<range.lowerBound])
            buffer.removeSubrange(...range.lowerBound)
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("data:") else { continue }
            // Keep the token's leading space (tokens often start with a space).
            // "data:" is 5 chars; the spec adds one separator space, so strip at most one.
            let afterColon = String(trimmed.dropFirst(5))
            let payload: String
            if afterColon.hasPrefix(" ") {
                payload = String(afterColon.dropFirst())
            } else {
                payload = afterColon
            }
            if payload == "[DONE]" { continue }
            if payload.isEmpty { continue }
            // 1) OpenAI-style JSON: {"choices":[{"delta":{"content":"..."}}]}
            if let d = payload.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
               let choices = obj["choices"] as? [[String: Any]],
               let delta = choices.first?["delta"] as? [String: Any],
               let content = delta["content"] as? String,
               !content.isEmpty {
                full += content
                DispatchQueue.main.async { self.onToken(content) }
                continue
            }
            // 2) Fallback: engine streams raw token strings (e.g. "data: hello")
            //    – that is what rust-core currently emits.
            full += payload
            let token = payload
            DispatchQueue.main.async { self.onToken(token) }
        }
    }

    func urlSession(_ session: URLSession,
                    task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        if let e = error {
            DispatchQueue.main.async { self.onToken("\n⚠️ \(e.localizedDescription)") }
        }
        DispatchQueue.main.async { self.onDone(self.full) }
        self.session = nil
    }
}
