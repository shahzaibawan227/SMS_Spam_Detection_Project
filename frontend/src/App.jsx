import { useEffect, useState } from "react";
import "./App.css";

function App() {
  const [apiStatus, setApiStatus] = useState("Checking...");
  const [smsText, setSmsText] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  // Store the selected LLM mode and its result.
  const [llmMode, setLlmMode] = useState("zero_shot");
  const [llmPrediction, setLlmPrediction] = useState(null);
  const [llmLoading, setLlmLoading] = useState(false);
  const [llmError, setLlmError] = useState("");
  // Store the preprocessing result and request status.
  const [preprocessResult, setPreprocessResult] = useState(null);
  const [preprocessLoading, setPreprocessLoading] = useState(false);
  const [preprocessError, setPreprocessError] = useState("");
  // Store tokenization results and request status.
  const [tokenizeResult, setTokenizeResult] = useState(null);
  const [tokenizeLoading, setTokenizeLoading] = useState(false);
  const [tokenizeError, setTokenizeError] = useState("");
  //vectorization
  const [vectorizeResult, setVectorizeResult] = useState(null);
  const [vectorizeError, setVectorizeError] = useState("");
  const [vectorizeLoading, setVectorizeLoading] = useState(false);
  // Stores the similarity endpoint's response.
  const [similarityResult, setSimilarityResult] = useState(null);

// Stores an error message if the similarity request fails.
  const [similarityError, setSimilarityError] = useState("");

// Tracks whether the similarity request is in progress.
  const [similarityLoading, setSimilarityLoading] = useState(false);
  // Stores the list of similar messages returned by the API.
  const [similaritySearchResult, setSimilaritySearchResult] = useState(null);

// Stores an error message if the search request fails.
  const [similaritySearchError, setSimilaritySearchError] = useState("");

// Tracks whether the similarity search is running.
  const [similaritySearchLoading, setSimilaritySearchLoading] = useState(false);

// Stores how many similar messages the user wants to retrieve.
  const [topN, setTopN] = useState(5);
  // Check whether the FastAPI backend is available.
  useEffect(() => {
    async function checkApiHealth() {
      try {
        const response = await fetch("/api/health");

        if (!response.ok) {
          throw new Error("Health check failed");
        }

        const data = await response.json();

        setApiStatus(
          data.status === "ok" ? "Connected" : "Unavailable"
        );
      } catch (error) {
        setApiStatus("Disconnected");
        console.error("API connection error:", error);
      }
    }

    checkApiHealth();
  }, []);

  // Send the SMS to the Logistic Regression endpoint.
  async function handleClassification() {
    if (!smsText.trim()) {
      setError("Please enter an SMS message first.");
      return;
    }

    setLoading(true);
    setError("");
    setPrediction(null);

    try {
      const response = await fetch("/api/classify/ml", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          text: smsText,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "The classification request failed."
        );
      }

      setPrediction(data);
    } catch (error) {
      setError(error.message);
    } finally {
      setLoading(false);
    }
  }
  // Send the SMS to the selected LLM classification mode.
async function handleLlmClassification() {
  if (!smsText.trim()) {
    setLlmError("Please enter an SMS message first.");
    return;
  }

  setLlmLoading(true);
  setLlmError("");
  setLlmPrediction(null);

  try {
    const response = await fetch("/api/classify/llm", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
        mode: llmMode,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || "The LLM classification request failed."
      );
    }

    setLlmPrediction(data);
  } catch (error) {
    setLlmError(error.message);
  } finally {
    setLlmLoading(false);
  }
}
// Run both classifiers on the current SMS message.
const handleCompareBoth = async () => {
  await Promise.all([
    handleClassification(),
    handleLlmClassification(),
  ]);
};
// Send the SMS to the FastAPI preprocessing endpoint.
async function handlePreprocess() {
  if (!smsText.trim()) {
    setPreprocessError("Please enter an SMS message first.");
    return;
  }

  setPreprocessLoading(true);
  setPreprocessError("");
  setPreprocessResult(null);

  try {
    const response = await fetch("/api/preprocess", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || "The preprocessing request failed."
      );
    }

    setPreprocessResult(data);
  } catch (error) {
    setPreprocessError(error.message);
  } finally {
    setPreprocessLoading(false);
  }
}
// Send the SMS to the FastAPI tokenization endpoint.
async function handleTokenize() {
  if (!smsText.trim()) {
    setTokenizeError("Please enter an SMS message first.");
    return;
  }

  setTokenizeLoading(true);
  setTokenizeError("");
  setTokenizeResult(null);

  try {
    const response = await fetch("/api/tokenize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || "The tokenization request failed."
      );
    }

    setTokenizeResult(data);
  } catch (error) {
    setTokenizeError(error.message);
  } finally {
    setTokenizeLoading(false);
  }
}
async function handleVectorize() {
  setVectorizeLoading(true);
  setVectorizeError("");
  setVectorizeResult(null);

  try {
    const response = await fetch("/api/vectorize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Vectorization request failed.");
    }

    setVectorizeResult(data);
  } catch (error) {
    setVectorizeError(error.message);
  } finally {
    setVectorizeLoading(false);
  }
}
// Sends the current SMS text to FastAPI for similarity analysis.
async function handleSimilarity() {
  // Start the loading state and clear any previous result or error.
  setSimilarityLoading(true);
  setSimilarityError("");
  setSimilarityResult(null);

  try {
    // Send the SMS text to the similarity endpoint.
    const response = await fetch("/api/similarity", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
      }),
    });

    // Parse the response body as JSON.
    const data = await response.json();

    // Convert unsuccessful HTTP responses into readable errors.
    if (!response.ok) {
      throw new Error(
        data.detail || "The similarity request failed."
      );
    }

    // Save the successful response for display in the frontend.
    setSimilarityResult(data);
  } catch (error) {
    // Show the error message in the similarity section.
    setSimilarityError(error.message);
  } finally {
    // Stop loading whether the request succeeds or fails.
    setSimilarityLoading(false);
  }
}
// Searches the dataset for the most similar messages to the current SMS.
async function handleSimilaritySearch() {
  // Start loading and clear any previous response or error.
  setSimilaritySearchLoading(true);
  setSimilaritySearchError("");
  setSimilaritySearchResult(null);

  try {
    // Send the SMS text and requested result count to FastAPI.
    const response = await fetch("/api/similarity/search", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: smsText,
        top_n: Number(topN),
      }),
    });

    // Parse the JSON response returned by the API.
    const data = await response.json();

    // Treat unsuccessful HTTP responses as errors.
    if (!response.ok) {
      throw new Error(
        data.detail || "The similarity search request failed."
      );
    }

    // Save the returned similar messages for display.
    setSimilaritySearchResult(data);
  } catch (error) {
    // Show the error message in the search section.
    setSimilaritySearchError(error.message);
  } finally {
    // Stop loading whether the request succeeds or fails.
    setSimilaritySearchLoading(false);
  }
}
  // Clear the input and previous result.
  // Clear the SMS input and all displayed results and errors.
function handleClear() {
  // Clear the shared SMS input.
  setSmsText("");

  // Clear ML classification output and errors.
  setPrediction(null);
  setError("");

  // Clear LLM classification output and errors.
  setLlmPrediction(null);
  setLlmError("");

  // Clear preprocessing output and errors.
  setPreprocessResult(null);
  setPreprocessError("");

  // Clear tokenization output and errors.
  setTokenizeResult(null);
  setTokenizeError("");

  // Clear vectorization output and errors.
  setVectorizeResult(null);
  setVectorizeError("");

  // Clear similarity output and errors.
  setSimilarityResult(null);
  setSimilarityError("");

  // Clear similarity search output and errors.
  setSimilaritySearchResult(null);
  setSimilaritySearchError("");
}
// Find the highest TF-IDF weight for relative bar visualization.
const maxFeatureWeight = vectorizeResult?.features?.length
  ? Math.max(
      ...vectorizeResult.features.map((feature) => feature.weight)
    )
  : 1;
  return (
    <main className="app-container">
      <header className="app-header">
        <div>
          <h1>SMS Spam Detection</h1>
          <p>NLP and LLM-powered SMS classification</p>
        </div>

        <div className="api-status">
          <span
            className={
              apiStatus === "Connected"
                ? "status-indicator connected"
                : "status-indicator disconnected"
            }
          />
          <span>API: {apiStatus}</span>
        </div>
      </header>
  {/* Quick navigation to the main dashboard tools. */}
  <nav className="dashboard-nav" aria-label="Dashboard navigation">
    <a href="#classifier">ML Classifier</a>
    <a href="#llm">LLM Classifier</a>
    <a href="#text-tools">Text Processing</a>
    <a href="#similarity">Similarity Search</a>
  </nav>
      <section className="dashboard-card" id="classifier">
        <h2>Test an SMS Message</h2>
        <p>
          Enter a message below and classify it using
          the Logistic Regression model.
        </p>

        <label htmlFor="sms-message">SMS Message</label>

        <textarea
          id="sms-message"
          value={smsText}
          onChange={(event) => setSmsText(event.target.value)}
          placeholder="Example: Congratulations! You have won a prize..."
          rows={6}
        />
        {/* Let users load example messages without typing them manually. */}
<div className="sample-messages">
  <span className="sample-label">Try an example:</span>

  <button
    type="button"
    className="sample-button"
    onClick={() =>
      setSmsText("Congratulations! You have won a free prize. Call now to claim your reward.")
    }
  >
    Spam example
  </button>

  <button
    type="button"
    className="sample-button"
    onClick={() =>
      setSmsText("Hi, are we still meeting for lunch tomorrow?")
    }
  >
    Ham example
  </button>
</div>
{/* Show the current SMS length to help users inspect their input. */}
<p className="character-count">
  Characters: {smsText.length}
</p>
        <div className="button-group">
          <button
            type="button"
            className="secondary-button"
            onClick={handleClear}
            disabled={loading}
          >
            Clear
          </button>

          <button
            type="button"
            className="primary-button"
            onClick={handleClassification}
            disabled={loading || !smsText.trim()}
          >
            {loading ? "Classifying..." : "Classify with ML"}
          </button>
        </div>

        {error && (
          <div className="error-message" role="alert">
            {error}
          </div>
        )}

        {prediction && (
          <section className="result-section">
            <h3>Classification Result</h3>

            {/* Display the predicted class and its probability scores. */}
<div className="prediction-card">
  {/* Show the predicted class with a class-specific text color. */}
  <h3>
    Prediction:{" "}
    <span
      className={
        prediction.prediction === "spam"
          ? "prediction-spam"
          : "prediction-ham"
      }
    >
      {prediction.prediction.toUpperCase()}
    </span>
  </h3>

  {/* Display the model's probability score for ham. */}
  <div className="probability-row">
    <span>Ham</span>
    <strong>
      {(prediction.probabilities.ham * 100).toFixed(2)}%
    </strong>
  </div>

  {/* Represent the ham probability with a horizontal bar. */}
  <div className="probability-track">
    <div
      className="probability-fill probability-fill-ham"
      style={{
        width: `${prediction.probabilities.ham * 100}%`,
      }}
    />
  </div>

  {/* Display the model's probability score for spam. */}
  <div className="probability-row">
    <span>Spam</span>
    <strong>
      {(prediction.probabilities.spam * 100).toFixed(2)}%
    </strong>
  </div>

  {/* Represent the spam probability with a horizontal bar. */}
  <div className="probability-track">
    <div
      className="probability-fill probability-fill-spam"
      style={{
        width: `${prediction.probabilities.spam * 100}%`,
      }}
    />
  </div>
</div>
          </section>
        )}
        <section className="llm-section" id="llm">
  <h2>LLM Classification</h2>

  <p>
    Compare zero-shot and few-shot classification
    using your locally hosted LLM models.
  </p>

  <label htmlFor="llm-mode">
    Classification Mode
  </label>

  <select
    id="llm-mode"
    value={llmMode}
    onChange={(event) => setLlmMode(event.target.value)}
  >
    <option value="zero_shot">Zero-Shot</option>
    <option value="few_shot">Few-Shot</option>
  </select>

  <div className="button-group">
    <button
      type="button"
      className="primary-button"
      onClick={handleLlmClassification}
      disabled={llmLoading || !smsText.trim()}
    >
      {llmLoading ? "Classifying..." : "Classify with LLM"}
    </button>
  </div>

  {llmError && (
    <div className="error-message" role="alert">
      {llmError}
    </div>
  )}

  {llmPrediction && (
    <section className="result-section">
      <h3>LLM Classification Result</h3>

      {/* Display the LLM's predicted class and available scores. */}
<div className="prediction-card">
  {/* Show which LLM classification mode produced this result. */}
  <p>
    <strong>Mode:</strong>{" "}
    {llmPrediction.mode === "zero_shot" ? "Zero-Shot" : "Few-Shot"}
  </p>

  {/* Display the predicted class. */}
  <h3>
    Prediction:{" "}
    <span
      className={
        llmPrediction.prediction === "spam"
          ? "prediction-spam"
          : "prediction-ham"
      }
    >
      {llmPrediction.prediction.toUpperCase()}
    </span>
  </h3>

  {/* Show probability-style scores when the API returns them. */}
  {llmPrediction.scores && (
    <>
      <div className="probability-row">
        <span>Ham</span>
        <strong>
          {(llmPrediction.scores.ham * 100).toFixed(2)}%
        </strong>
      </div>

      <div className="probability-track">
        <div
          className="probability-fill probability-fill-ham"
          style={{
            width: `${llmPrediction.scores.ham * 100}%`,
          }}
        />
      </div>

      <div className="probability-row">
        <span>Spam</span>
        <strong>
          {(llmPrediction.scores.spam * 100).toFixed(2)}%
        </strong>
      </div>

      <div className="probability-track">
        <div
          className="probability-fill probability-fill-spam"
          style={{
            width: `${llmPrediction.scores.spam * 100}%`,
          }}
        />
      </div>
    </>
  )}

  {/* Show the generated text when the API returns raw output instead of scores. */}
  {llmPrediction.raw_output && (
    <div className="llm-raw-output">
      <strong>Model output:</strong>
      <p>{llmPrediction.raw_output}</p>
    </div>
  )}
</div>
    </section>
  )}
</section>
{/* Compare the existing ML and LLM predictions. */}
<section id="comparison" className="tool-section comparison-section">
  <h2>Model Comparison</h2>
  <p className="section-description">
    Compare how the ML and LLM models classify the same SMS message.
  </p>

  <div className="comparison-grid">
    <div className="comparison-card">
      <h3>Machine Learning</h3>

      <p className="comparison-label">Prediction</p>
      <p className="comparison-value">
        {prediction?.prediction ?? "Run the ML classifier first"}
      </p>

      {prediction?.probabilities && (
        <div className="comparison-details">
          <p>
            Ham:{" "}
            {(prediction.probabilities.ham * 100).toFixed(1)}%
          </p>
          <p>
            Spam:{" "}
            {(prediction.probabilities.spam * 100).toFixed(1)}%
          </p>
        </div>
      )}
      
    </div>

    <div className="comparison-card">
      <h3>Large Language Model</h3>

      <p className="comparison-label">Prediction</p>
      <p className="comparison-value">
        {llmPrediction?.prediction ??
          llmPrediction?.raw_output ??
          "Run the LLM classifier first"}
      </p>

      {llmPrediction?.scores && (
        <div className="comparison-details">
          <p>
            Ham:{" "}
            {(llmPrediction.scores.ham * 100).toFixed(1)}%
          </p>
          <p>
            Spam:{" "}
            {(llmPrediction.scores.spam * 100).toFixed(1)}%
          </p>
        </div>
      )}
    </div>
    <button
  type="button"
  className="primary-button"
  onClick={handleCompareBoth}
  disabled={!smsText.trim()}
>
  Compare Both Models
</button>
  </div>
</section>
<section className="preprocess-section"  id="text-tools">
  <h2>Text Preprocessing</h2>

  <p>
    Clean and normalize the SMS message using your
    existing preprocessing service.
  </p>

  <div className="button-group">
    <button
      type="button"
      className="primary-button"
      onClick={handlePreprocess}
      disabled={preprocessLoading || !smsText.trim()}
    >
      {preprocessLoading
        ? "Processing..."
        : "Preprocess SMS"}
    </button>
  </div>

  {preprocessError && (
    <div className="error-message" role="alert">
      {preprocessError}
    </div>
  )}

 {preprocessResult && (
  <section className="preprocessing-result">
    <div className="result-heading">
      <div>
        <h3>Preprocessing Results</h3>
        <p>Original message compared with its normalized version.</p>
      </div>

      <span className="result-status">Completed</span>
    </div>

    <div className="preprocessing-grid">
      <article className="preprocessing-output original-output">
        <div className="output-heading">
          <span className="output-number">01</span>
          <h4>Original SMS</h4>
        </div>

        <p className="output-text">
          {preprocessResult.original_text}
        </p>
      </article>

      <article className="preprocessing-output cleaned-output">
        <div className="output-heading">
          <span className="output-number">02</span>
          <h4>Cleaned SMS</h4>
        </div>

        <p className="output-text">
          {preprocessResult.cleaned_text}
        </p>
      </article>
    </div>
  </section>
)}
</section>
<section className="tokenize-section">
  <h2>Text Tokenization</h2>

  <p>
    Compare how BPE and WordPiece break the SMS
    message into tokens.
  </p>

  <div className="button-group">
    <button
      type="button"
      className="primary-button"
      onClick={handleTokenize}
      disabled={tokenizeLoading || !smsText.trim()}
    >
      {tokenizeLoading
        ? "Tokenizing..."
        : "Tokenize SMS"}
    </button>
  </div>

  {tokenizeError && (
    <div className="error-message" role="alert">
      {tokenizeError}
    </div>
  )}

  {tokenizeResult && (
    <section className="result-section">
      <h3>Tokenization Results</h3>

      <div className="tokenizer-result">
        <h4>Cleaned Text</h4>
        <p>{tokenizeResult.cleaned_text}</p>
      </div>

      <div className="tokenizer-result">
        <h4>BPE Tokens</h4>

        <div className="token-list">
          {tokenizeResult.bpe.tokens.map((token, index) => (
            <span className="token-chip" key={index}>
              {token}
            </span>
          ))}
        </div>

        <p>
          <strong>Token IDs:</strong>{" "}
          {tokenizeResult.bpe.token_ids.join(", ")}
        </p>
      </div>

      <div className="tokenizer-result">
        <h4>WordPiece Tokens</h4>

        <div className="token-list">
          {tokenizeResult.wordpiece.tokens.map((token, index) => (
            <span className="token-chip" key={index}>
              {token}
            </span>
          ))}
        </div>

        <p>
          <strong>Token IDs:</strong>{" "}
          {tokenizeResult.wordpiece.token_ids.join(", ")}
        </p>
      </div>
    </section>
  )}
</section>
<section className="tool-section">
  <h2>TF-IDF Vectorization</h2>

  <button
    type="button"
    onClick={handleVectorize}
    disabled={vectorizeLoading || !smsText.trim()}
  >
    {vectorizeLoading ? "Vectorizing..." : "Vectorize Text"}
  </button>

  {vectorizeError && (
    <p className="error-message">{vectorizeError}</p>
  )}
{vectorizeResult && (
  <div className="vectorization-results">

    <div className="vectorization-summary">
      <article className="vector-stat-card">
        <span className="vector-stat-label">Vocabulary Dimensions</span>
        <strong>{vectorizeResult.dimensions.toLocaleString()}</strong>
        <small>Total available features</small>
      </article>

      <article className="vector-stat-card">
        <span className="vector-stat-label">Active Features</span>
        <strong>{vectorizeResult.non_zero_features}</strong>
        <small>Non-zero TF-IDF values</small>
      </article>

      <article className="vector-stat-card">
        <span className="vector-stat-label">Displayed Terms</span>
        <strong>{vectorizeResult.features?.length ?? 0}</strong>
        <small>Important extracted terms</small>
      </article>
    </div>

    <div className="feature-analysis">
      <div className="feature-analysis-heading">
        <div>
          <h3>Important TF-IDF Features</h3>
          <p>Terms ranked by their TF-IDF weights.</p>
        </div>
        <span className="feature-count">
          {vectorizeResult.features?.length ?? 0} terms
        </span>
      </div>

      {vectorizeResult.features?.length > 0 ? (
        <div className="feature-list">
          {vectorizeResult.features.map((feature, index) => (
            <article
              className="feature-item"
              key={`${feature.term}-${index}`}
            >
              <div className="feature-information">
                <strong>{feature.term}</strong>
                <span>{feature.weight.toFixed(4)}</span>
              </div>

              <div className="feature-track">
                <div
                  className="feature-fill"
                  style={{
                    width: `${(feature.weight / maxFeatureWeight) * 100}%`
                  }}
                />
              </div>
            </article>
          ))}
        </div>
      ) : (
        <p>No non-zero features were returned.</p>
      )}
    </div>

  </div>
)}
</section>
{/* Similarity analysis tool */}
<section className="tool-section" id="similarity">
  <h2>Text Similarity</h2>

  {/* Sends the current SMS text to the similarity handler. */}
  <button
    type="button"
    onClick={handleSimilarity}
    disabled={similarityLoading || !smsText.trim()}
  >
    {similarityLoading ? "Analyzing..." : "Analyze Similarity"}
  </button>

  {/* Display an error if the API request fails. */}
  {similarityError && (
    <p className="error-message">{similarityError}</p>
  )}

  {/* Display the API response as formatted JSON. */}
  {similarityResult && (
  <div className="similarity-analysis">

    <div className="similarity-query-card">
      <span className="similarity-label">YOUR INPUT MESSAGE</span>
      <p>{similarityResult.query}</p>
    </div>

    {similarityResult.best_match && (
      <>
        <div className="similarity-overview">
          <div>
            <span className="similarity-label">BEST MATCH SCORE</span>
            <h3>
              {(similarityResult.best_match.score * 100).toFixed(2)}%
            </h3>
            <p>Cosine similarity</p>
          </div>

          <span
            className={
              similarityResult.best_match.label?.toLowerCase() === "spam"
                ? "match-label spam-label"
                : "match-label ham-label"
            }
          >
            {similarityResult.best_match.label?.toUpperCase()}
          </span>
        </div>

        <div className="similarity-meter">
          <div
            className="similarity-meter-fill"
            style={{
              width: `${Math.max(
                0,
                Math.min(
                  100,
                  similarityResult.best_match.score * 100
                )
              )}%`
            }}
          />
        </div>

        <article className="best-match-card">
          <div className="best-match-heading">
            <span className="match-rank">01</span>
            <h3>Most Similar Message</h3>
          </div>

          <p>{similarityResult.best_match.text}</p>

          <div className="best-match-footer">
            <span>Dataset classification</span>
            <strong>{similarityResult.best_match.label}</strong>
          </div>
        </article>
      </>
    )}

  </div>
)}
</section>
{/* Search for multiple similar SMS messages. */}
<section className="tool-section">
  <h2>Similar Message Search</h2>

  {/* Lets the user choose how many matches to retrieve. */}
  <label htmlFor="top-n-input">Number of matches:</label>
  <input
    id="top-n-input"
    type="number"
    min="1"
    max="20"
    value={topN}
    onChange={(event) => setTopN(event.target.value)}
  />

  {/* Starts the similarity search using the shared SMS text. */}
  <button
    type="button"
    onClick={handleSimilaritySearch}
    disabled={
      similaritySearchLoading ||
      !smsText.trim() ||
      Number(topN) < 1
    }
  >
    {similaritySearchLoading ? "Searching..." : "Search Similar Messages"}
  </button>

  {/* Displays an error if the request fails. */}
  {similaritySearchError && (
    <p className="error-message">{similaritySearchError}</p>
  )}

  {/* Displays the API response as formatted JSON. */}
  {/* Display the query and each matching SMS as a separate result card. */}
{similaritySearchResult && (
  <div className="similarity-results">
    <p>
      <strong>Search query:</strong> {similaritySearchResult.query}
    </p>

    {similaritySearchResult.results.map((match) => (
      <article className="similarity-card" key={match.rank}>
        <h3>Match #{match.rank}</h3>

        <p>
          <strong>Similarity score:</strong>{" "}
          {match.score.toFixed(4)}
        </p>

        <p>
          <strong>Label:</strong> {match.label}
        </p>

        <p>
          <strong>Message:</strong> {match.text}
        </p>
      </article>
    ))}
  </div>
)}
</section>
      </section>

      <footer>
        <p>SMS Spam Detection Project | React + FastAPI</p>
      </footer>
    </main>
  );
}

export default App;