document.getElementById("optimizeBtn").addEventListener("click", async () => {
  const prompt = document.getElementById("userPrompt").value;
  const resultBox = document.getElementById("result");
  resultBox.textContent = "⏳ Optimizing...";

  try {
    const response = await fetch("http://localhost:8000/optimize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt: prompt }),
    });

    if (!response.ok) {
      throw new Error("Failed to connect to the backend.");
    }

    const data = await response.json();
    resultBox.textContent = data.optimized_prompt || "⚠️ No response received.";
  } catch (err) {
    resultBox.textContent = `❌ Error: ${err.message}`;
  }
});
