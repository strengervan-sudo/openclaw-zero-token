/**
 * Multi-Model Reasoning Automation
 *
 * Demonstrates how to use multiple models to solve a complex task:
 * 1. Plan with a reasoning model (DeepSeek R1)
 * 2. Execute steps with a fast model (GPT-4)
 * 3. Verify with a high-context model (Claude 3.5 Sonnet)
 */

import { QueryOrchestrator } from "../../src/zero-token/extensions/askonce/src/askonce/query-orchestrator.js";

async function runAutomation(task: string) {
  const orchestrator = new QueryOrchestrator();

  console.log("Step 1: Planning with DeepSeek R1...");
  const planResult = await orchestrator.query({
    question: `Create a detailed plan to: ${task}`,
    models: ["deepseek-web/deepseek-reasoner"]
  });
  const plan = planResult.responses[0]?.text;
  console.log("Plan:", plan);

  console.log("\nStep 2: Executing with GPT-4...");
  const execResult = await orchestrator.query({
    question: `Follow this plan and provide the final output: ${plan}`,
    models: ["chatgpt-web/gpt-4"]
  });
  const output = execResult.responses[0]?.text;
  console.log("Output:", output);

  console.log("\nStep 3: Verifying with Claude 3.5 Sonnet...");
  const verifyResult = await orchestrator.query({
    question: `Review this output against the task and plan. Point out any errors or improvements:
    Task: ${task}
    Plan: ${plan}
    Output: ${output}`,
    models: ["claude-web/claude-sonnet-4-6"]
  });
  console.log("Verification:", verifyResult.responses[0]?.text);
}

const task = "Write a python script that scrapes hacker news and sends a summary to telegram.";
runAutomation(task).catch(console.error);
