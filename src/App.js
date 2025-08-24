import React, { useState } from "react";
import * as tf from "@tensorflow/tfjs";
import Plot from "react-plotly.js";
import Papa from "papaparse";
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [plots, setPlots] = useState([]);
  const [metrics, setMetrics] = useState({});

  const handleFileUpload = (e) => {
    setFile(e.target.files[0]);
  };

  const startAnalysis = () => {
    if (!file) {
      alert("Please upload a CSV file first!");
      return;
    }

    setLoading(true);

    Papa.parse(file, {
      complete: (results) => {
        let data = results.data;
        let header = data[0];
        data = data.slice(5).filter((row) => row.length === header.length);
        const numericData = data.map((row) =>
          row.map((val) => (isNaN(val) ? val : Number(val)))
        );

        runAllAnalysis(header, numericData);
      },
      dynamicTyping: true,
    });
  };

  const runAllAnalysis = async (columns, data) => {
    let viz = {};
    let stats = {};

    //Logistic Regression ---
    const xs = data.map((d, i) => [i]);
    const ys = data.map((d) => (typeof d[0] === "number" ? d[0] : 0));

    const xArr = xs.map((v) => v[0]);
    const lrModel = tf.sequential();
    lrModel.add(tf.layers.dense({ units: 1, inputShape: [1], activation: "sigmoid" }));
    lrModel.compile({ optimizer: "sgd", loss: "binaryCrossentropy" });

    const xTensor = tf.tensor2d(xArr, [xArr.length, 1]);
    const yTensor = tf.tensor2d(ys, [ys.length, 1]);

    await lrModel.fit(xTensor, yTensor, { epochs: 20 });
    const preds = lrModel.predict(xTensor).arraySync().map((v) => v[0]);

    // Compute pseudo accuracy
    const acc = preds.filter((p, i) => Math.round(p) === ys[i]).length / ys.length;

    const weights = lrModel.getWeights();
    const w = await weights[0].array();
    const b = await weights[1].array();

    stats.logistic = { accuracy: acc, weight: w[0][0].toFixed(4), bias: b[0].toFixed(4) };

    viz.logistic = {
      data: [
        { x: xArr, y: ys, mode: "markers", name: "Actual Data" },
        { x: xArr, y: preds, mode: "lines", name: "Regression Line" },
      ],
      layout: { title: { text: "Logistic Regression" }, xaxis: { title: "Index" }, yaxis: { title: "Target" } },
    };

    //K-Means ---
    let points = data.map((d) => [Number(d[1]) || 0, Number(d[2]) || 0]);
    let centroids = [points[0], points[1], points[2]];
    let clusters = Array(points.length).fill(0);

    for (let iter = 0; iter < 5; iter++) {
      clusters = points.map((p) =>
        centroids.reduce((best, c, i) => {
          const dist = Math.hypot(p[0] - c[0], p[1] - c[1]);
          return dist < best.dist ? { i, dist } : best;
        }, { i: 0, dist: Infinity }).i
      );
      centroids = centroids.map((_, ci) => {
        const members = points.filter((_, i) => clusters[i] === ci);
        if (members.length === 0) return [0, 0];
        return [
          members.reduce((a, b) => a + b[0], 0) / members.length,
          members.reduce((a, b) => a + b[1], 0) / members.length,
        ];
      });
    }

    viz.kmeans = {
      data: [
        { x: points.map((p) => p[0]), y: points.map((p) => p[1]), mode: "markers", marker: { color: clusters }, name: "Data Points" },
        { x: centroids.map((c) => c[0]), y: centroids.map((c) => c[1]), mode: "markers", marker: { color: "red", size: 12, symbol: "x" }, name: "Centroids" },
      ],
      layout: { title: { text: "K-Means Clustering" }, xaxis: { title: columns[1] }, yaxis: { title: columns[2] } },
    };

    // Parameter Estimation ---
    const nums = data.map((row) => (typeof row[0] === "number" ? row[0] : 0));
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;

    stats.parameter = { mean: mean.toFixed(3), variance: variance.toFixed(3) };

    viz.parameter = {
      data: [{ x: nums, type: "histogram" }],
      layout: { title: { text: "Parameter Estimation (Distribution)" }, xaxis: { title: columns[0] }, yaxis: { title: "Frequency" } },
    };

    // Natural Language Processing ---
    const textCol = data.map((row) => String(row[3] || ""));
    const words = textCol.join(" ").toLowerCase().split(/\W+/);
    const wordCount = {};
    words.forEach((w) => {
      if (w) wordCount[w] = (wordCount[w] || 0) + 1;
    });
    const topWords = Object.entries(wordCount).sort((a, b) => b[1] - a[1]).slice(0, 10);

    stats.nlp = { topWords };

    viz.nlp = {
      data: [{ x: topWords.map((w) => w[0]), y: topWords.map((w) => w[1]), type: "bar" }],
      layout: { title: { text: "NLP Word Frequency" }, xaxis: { title: "Word" }, yaxis: { title: "Count" } },
    };

    // Overall Quality Pie Chart---
    const lrScore = acc;
    const varScore = 1 / (1 + variance); // lower variance = higher score
    const nlpScore = topWords.length / 10; // proportion of diversity

    viz.quality = {
      data: [{
        labels: ["Logistic Regression", "Parameter Estimation", "NLP"],
        values: [lrScore, varScore, nlpScore],
        type: "pie",
      }],
      layout: { title: { text: "Overall Analysis" } },
    };

    setPlots(Object.values(viz));
    setMetrics(stats);
    setLoading(false);
  };

  return (
    <div className="App">
      <h2>Machine Learning Analysis Project Made by Md Ohidur Rahman - S_ID: 221002406</h2>
      <input type="file" accept=".csv" onChange={handleFileUpload} />
      <button onClick={startAnalysis} disabled={loading}>
        {loading ? "Analyzing..." : "Start Analysis"}
      </button>

      {loading && <div className="loader">🔄 Analyzing...</div>}

      {plots.map((p, idx) => (
        <Plot key={idx} data={p.data} layout={p.layout} />
      ))}

      {/* Show manual values */}
      {metrics.logistic && (
        <div>
          <h3>Logistic Regression Parameters</h3>
          <p>Accuracy: {metrics.logistic.accuracy.toFixed(3)}</p>
          <p>Weight: {metrics.logistic.weight}</p>
          <p>Bias: {metrics.logistic.bias}</p>
        </div>
      )}

      {metrics.parameter && (
        <div>
          <h3>Parameter Estimation</h3>
          <p>Mean: {metrics.parameter.mean}</p>
          <p>Variance: {metrics.parameter.variance}</p>
        </div>
      )}

      {metrics.nlp && (
        <div>
          <h3>Natural Language Processing</h3>
          <ul>
            {metrics.nlp.topWords.map(([word, count], idx) => (
              <li key={idx}>{word}: {count}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;