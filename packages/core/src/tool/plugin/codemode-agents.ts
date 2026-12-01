/// <reference path="../../markdown.d.ts" />

export * as CodeModeAgentsPlugin from "./codemode-agents.js"

import { ToolFailure } from "@opencode/ai/effect"
import type { Context } from "@opencode/plugin/effect/plugin"
import type { SessionHooks } from "@opencode/plugin/effect/session"
import { Effect, Result, type Schema, Scope } from "effect"
import { Agent } from "../../agent.js"
import { CodeModeAgents } from "../../codemode/agents.js"
import { Config } from "../../config.js"
import { Flag } from "../../flag.js"
import { Job } from "../../job.js"
import { Model } from "../../model.js"
import { Permission } from "../../permission.js"
import { AbsolutePath } from "../../schema.js"
import { Session } from "../../session.js"
import type { SessionMessage } from "../../session/message.js"
import { SessionSchema } from "../../session/schema.js"
import { SubagentCompletion } from "../../session/subagent-completion.js"
import { SubagentDepth } from "../../session/subagent-depth.js"
import { toSessionError } from "../../session/to-session-error.js"
import { Skill } from "../../skill.js"
import { CodeModeWorker } from "./codemode-worker.js"
import { resolveModelRef } from "./subagent.js"
import skillContent from "./codemode-agents.md" with { type: "text" }

/** The tool an agent() child with a schema returns its result through. Only those children see it. */
export const OUTPUT_TOOL = CodeModeAgents.OUTPUT_TOOL

const DEFAULT_AGENT = "general"
const LLM_ATTEMPTS = 3

export const SkillDescription =
  "Read before writing a Code Mode script that calls agent(), agents.start() or llm(): the full API, schemas, and patterns for fanning work out, verifying it and combining the results."

export const Plugin = {
  id: "opencode.tool.codemode-agents",
  effect: Effect.fn("CodeModeAgentsPlugin")(function* (ctx: Context) {
    if (!(yield* Flag.enabled("codemode_agents"))) return
    const sessions = yield* Session.Service
    const agents = yield* Agent.Service
    const config = yield* Config.Service
    const permission = yield* Permission.Service
    const models = yield* Model.Service
    const registry = yield* CodeModeAgents.Service
    const skills = yield* Skill.Service
    const jobs = yield* Job.Service
    const pluginScope = yield* Effect.scope

    const expectedOutput = (sessionID: SessionSchema.ID) =>
      sessions.get(sessionID).pipe(
        Effect.map((session) => {
          if (!CodeModeAgents.isOpenWorker(session.id)) return undefined
          const marker = CodeModeAgents.sessionMarker(session.id, session.metadata)
          if (!marker?.structured || marker.closed === true || marker.schema === undefined) return undefined
          return { schema: marker.schema, wrapped: marker.wrapped === true }
        }),
        Effect.orElseSucceed(() => undefined),
      )

    yield* ctx.tool
      .transform((editor) =>
        editor.add({
          name: OUTPUT_TOOL,
          options: { codemode: false },
          description:
            "Return your final result to the script that started you. Call it once when your work is done; your turn ends immediately once the result is accepted.",
          // Each child is shown its own schema by the context hook below; the result is checked against it here.
          input: { type: "object" },
          execute: (input: unknown, context) =>
            Effect.gen(function* () {
              const expected = yield* expectedOutput(context.sessionID)
              if (expected === undefined)
                return yield* new ToolFailure({
                  message: `${OUTPUT_TOOL} only works in an agent started by a Code Mode script with a schema.`,
                })
              const compiled = CodeModeAgents.compile(expected.schema, expected.wrapped)
              if (Result.isFailure(compiled))
                return yield* new ToolFailure({ message: `Invalid stored output schema: ${compiled.failure}` })
              const checked = CodeModeAgents.check(compiled.success, input)
              if (Result.isFailure(checked))
                return yield* new ToolFailure({
                  message: `The result does not match the required schema:\n${checked.failure}\n\nCall ${OUTPUT_TOOL} again with a corrected result.`,
                })
              return { content: "Result recorded and returned to the script." }
            }),
        }),
      )
      .pipe(Effect.orDie)

    const shape = (event: SessionHooks["context"]) =>
      Effect.gen(function* () {
        const tool = event.tools[OUTPUT_TOOL]
        if (tool === undefined) return
        const expected = yield* expectedOutput(event.sessionID)
        if (expected === undefined) {
          delete event.tools[OUTPUT_TOOL]
          return
        }
        tool.input = expected.schema
      })
    yield* ctx.session.hook("context", shape)
    yield* ctx.session.hook("compaction", shape)
    yield* ctx.session.hook("generate", shape)

    const cancelPendingInbox = (sessionID: SessionSchema.ID) =>
      Effect.gen(function* () {
        const pending = yield* sessions.inbox(sessionID).pipe(Effect.orElseSucceed(() => []))
        yield* Effect.forEach(
          pending,
          (item) => sessions.cancelInbox({ sessionID, inboxID: item.id }).pipe(Effect.ignore),
          { discard: true },
        )
      })

    // Stops and joins everything a worker owns: queued inbox items, background jobs, its active execution, and any
    // descendants. Marks children stopping before cancelling their jobs so no late settlement reports to a parent.
    const stopTree = (sessionID: SessionSchema.ID): Effect.Effect<void> =>
      Effect.gen(function* () {
        CodeModeAgents.markStopping(sessionID)
        return yield* Effect.gen(function* () {
          const stoppedChildren = new Set<SessionSchema.ID>()
          while (true) {
            yield* cancelPendingInbox(sessionID)
            const knownChildren = yield* sessions.list({ parentID: sessionID, limit: 1000 }).pipe(Effect.orDie)
            for (const item of knownChildren.data) CodeModeAgents.markStopping(item.id)
            yield* Effect.gen(function* () {
              yield* jobs.cancelSession(sessionID)
              yield* sessions.interrupt(sessionID)
              yield* sessions.wait(sessionID).pipe(Effect.catchTag("Session.NotFoundError", () => Effect.void))
              yield* jobs.cancelSession(sessionID)
              const children = yield* sessions.list({ parentID: sessionID, limit: 1000 }).pipe(Effect.orDie)
              for (const item of children.data) {
                stoppedChildren.add(item.id)
                yield* stopTree(item.id)
              }
            }).pipe(
              Effect.ensuring(
                Effect.sync(() => {
                  for (const item of knownChildren.data) CodeModeAgents.unmarkStopping(item.id)
                }),
              ),
            )
            const remainingInbox = yield* sessions.inbox(sessionID).pipe(Effect.orElseSucceed(() => []))
            const stillActive = (yield* sessions.active).has(sessionID)
            const nextChildren = yield* sessions.list({ parentID: sessionID, limit: 1000 }).pipe(Effect.orDie)
            const hasNewChild = nextChildren.data.some((item) => !stoppedChildren.has(item.id))
            if (remainingInbox.length === 0 && !stillActive && !hasNewChild) return
          }
        }).pipe(Effect.ensuring(Effect.sync(() => CodeModeAgents.unmarkStopping(sessionID))))
      })

    // Only inspects assistant messages created after `afterID`, so a later ask() never reads a prior turn's output.
    const recordedOutput = (
      childID: SessionSchema.ID,
      output: CodeModeAgents.Output,
      afterID: SessionMessage.ID | undefined,
    ) =>
      sessions.messages({ sessionID: childID, order: "desc", type: "assistant" }).pipe(
        Effect.map((messages) => {
          for (const message of messages) {
            if (afterID !== undefined && message.id === afterID) break
            if (message.type !== "assistant") continue
            for (const part of [...message.content].reverse()) {
              if (part.type !== "tool" || part.name !== OUTPUT_TOOL || part.state.status !== "completed") continue
              const checked = CodeModeAgents.check(output, part.state.input)
              if (Result.isSuccess(checked)) return { value: checked.success }
            }
          }
          return undefined
        }),
      )

    const start = Effect.fn("CodeModeAgents.start")(function* (
      input: CodeModeAgents.StartInput,
      execution: Parameters<CodeModeAgents.Implementation["start"]>[1],
    ): Effect.fn.Return<CodeModeAgents.Worker, unknown> {
      const parent = yield* sessions.get(execution.sessionID)
      const depth = yield* SubagentDepth.reached(parent, sessions, config)
      if (depth !== undefined)
        return yield* fail(
          `agent() cannot start agents this deep (limit ${depth}). Increase "experimental.subagent_depth" to allow nested agents.`,
        )
      const info = yield* agents.resolve(input.agent ?? DEFAULT_AGENT)
      if (info === undefined) return yield* fail(`Unknown agent: ${input.agent ?? DEFAULT_AGENT}`)
      if (info.mode === "primary") return yield* fail(`Agent ${info.id} cannot run as a subagent`)
      yield* permission.assert({
        action: "subagent",
        resources: [info.id],
        save: [info.id],
        ...Permission.invocation(execution),
      })
      const baseModel =
        input.model === undefined ? (info.model ?? parent.model) : yield* resolveModelRef(models, input.model)
      const model = yield* applyEffort(models, baseModel, input.effort, false)
      const id = SessionSchema.ID.create()
      const markerFor = (output?: CodeModeAgents.Output, closed?: boolean): Record<string, Schema.Json> => ({
        childID: id,
        structured: output !== undefined,
        ...(output === undefined ? {} : { schema: output.json as Schema.Json, wrapped: output.wrapped }),
        ...(closed === true ? { closed: true } : {}),
      })
      // Uninterruptible once validation and permissions pass so session creation, live registration, mailbox startup,
      // and caller scope cleanup happen with no interruption boundary in between.
      return yield* Effect.uninterruptible(
        Effect.gen(function* () {
          const child = yield* sessions.create({
            id,
            parentID: parent.id,
            title: input.label ?? info.id,
            agent: info.id,
            model,
            // Stored permanently on the child so schema validation, read-only guards, and restart cleanup never lose it.
            metadata: { ...(parent.metadata ?? {}), [CodeModeAgents.METADATA_KEY]: markerFor(undefined) },
            // Deny-by-default subagents such as `explore` strip tools outside their allowlist; let workers wait on
            // their own background jobs and return structured answers on any ask() turn.
            permissions: [
              ...(parent.permissions ?? []),
              { action: "wait", resource: "*", effect: "allow" },
              { action: OUTPUT_TOOL, resource: "*", effect: "allow" },
            ],
          })
          const workerScope = yield* Scope.fork(pluginScope)
          CodeModeAgents.openWorker(child.id)
          yield* Scope.addFinalizer(
            workerScope,
            Effect.sync(() => CodeModeAgents.releaseWorker(child.id)),
          )

          const setMarker = (output?: CodeModeAgents.Output, closed?: boolean) =>
            Effect.gen(function* () {
              const current = yield* sessions.get(child.id)
              yield* sessions.setMetadata({
                sessionID: child.id,
                metadata: { ...(current.metadata ?? {}), [CodeModeAgents.METADATA_KEY]: markerFor(output, closed) },
              })
            })

          // Runs one turn until idle, admitting the prompt with resume: false so execution runs through sessions.resume.
          const drainTurn = (text: string): Effect.Effect<SessionMessage.Info | undefined, CodeModeAgents.CallError> =>
            Effect.gen(function* () {
              const [before] = yield* sessions.messages({
                sessionID: child.id,
                limit: 1,
                order: "desc",
                type: "assistant",
              })
              yield* sessions.prompt({ sessionID: child.id, text, resume: false })
              yield* sessions
                .resume(child.id)
                .pipe(
                  Effect.onInterrupt(() =>
                    sessions.interrupt(child.id).pipe(Effect.andThen(sessions.wait(child.id).pipe(Effect.ignore))),
                  ),
                )
              const [last] = yield* sessions.messages({
                sessionID: child.id,
                limit: 1,
                order: "desc",
                type: "assistant",
              })
              if (last === undefined || last.id === before?.id) return undefined
              if (last.type === "assistant" && last.error !== undefined)
                return yield* new CodeModeAgents.CallError({
                  message: `${last.error.message} (session ${child.id})`,
                  limit: isLimit(last.error.type),
                })
              return last
            }).pipe(Effect.mapError(callError))

          const runAsk = (
            askInput: CodeModeAgents.AskInput,
            isClosing: () => boolean,
          ): Effect.Effect<unknown, CodeModeAgents.CallError> =>
            Effect.gen(function* () {
              const output = askInput.output
              const [beforeAsk] = yield* sessions.messages({
                sessionID: child.id,
                limit: 1,
                order: "desc",
                type: "assistant",
              })
              const askAfterID = beforeAsk?.id
              const firstTurn = (yield* sessions.messages({ sessionID: child.id, limit: 1, type: "user" })).length === 0
              const promptText = firstTurn
                ? frame(askInput.message, output !== undefined)
                : output === undefined
                  ? askInput.message
                  : followUpStructured(askInput.message)
              return yield* Effect.gen(function* () {
                if (output === undefined) {
                  const last = yield* drainTurn(promptText)
                  return last === undefined || last.id === askAfterID ? "" : SubagentCompletion.text(last)
                }
                if (isClosing()) return yield* fail(`Worker ${child.id} is closed.`)
                yield* setMarker(output)
                yield* drainTurn(promptText)
                const first = yield* recordedOutput(child.id, output, askAfterID)
                if (first !== undefined) return first.value
                // One reminder: a model that answered in text usually calls the tool when told.
                yield* drainTurn(
                  `You ended without calling ${OUTPUT_TOOL}. Call it now with your result, and do nothing else.`,
                )
                const second = yield* recordedOutput(child.id, output, askAfterID)
                if (second === undefined)
                  return yield* fail(
                    `The agent finished without returning a result that matches the schema (session ${child.id}).`,
                  )
                return second.value
              }).pipe(
                Effect.ensuring(
                  output === undefined
                    ? Effect.void
                    : Effect.suspend(() => (isClosing() ? Effect.void : setMarker(undefined).pipe(Effect.ignore))),
                ),
              )
            }).pipe(Effect.mapError(callError))

          const listJobs = (): Effect.Effect<ReadonlyArray<CodeModeAgents.WorkerJob>, CodeModeAgents.CallError> =>
            jobs.backgroundJobs.pipe(
              Effect.map((items) =>
                items.flatMap((item): ReadonlyArray<CodeModeAgents.WorkerJob> => {
                  if (item.sessionID !== child.id || item.status !== "running") return []
                  if (item.kind === "shell") {
                    return [
                      {
                        id: item.id,
                        kind: "shell",
                        title: item.title ?? item.command,
                        command: item.command,
                        status: "running",
                        startedAt: item.time.started,
                      },
                    ]
                  }
                  if (item.kind === "codemode") {
                    return [
                      {
                        id: item.id,
                        kind: "codemode",
                        title: item.title ?? "Code Mode script",
                        status: "running",
                        startedAt: item.time.started,
                      },
                    ]
                  }
                  return []
                }),
              ),
              Effect.mapError(callError),
            )

          const worker = yield* CodeModeWorker.make({
            id: child.id,
            scope: workerScope,
            gate:
              input.gate ??
              ((effect, retries = 0) => effect.pipe(Effect.retry({ times: retries, while: (error) => !error.limit }))),
            runAsk,
            listJobs,
            onStop: () =>
              Effect.gen(function* () {
                yield* cancelPendingInbox(child.id)
                yield* sessions.interrupt(child.id)
                yield* sessions.wait(child.id).pipe(Effect.catchTag("Session.NotFoundError", () => Effect.void))
                yield* cancelPendingInbox(child.id)
              }),
            onClose: () =>
              Effect.gen(function* () {
                yield* setMarker(undefined, true).pipe(Effect.ignore)
                yield* stopTree(child.id).pipe(Effect.ignore)
              }),
            callError,
          })
          if (input.onStart !== undefined) yield* input.onStart(worker)
          return worker
        }),
      )
    })

    const llm = Effect.fn("CodeModeAgents.llm")(function* (
      input: CodeModeAgents.LlmInput,
      execution: Parameters<CodeModeAgents.Implementation["llm"]>[1],
    ): Effect.fn.Return<unknown, unknown> {
      const parent = yield* sessions.get(execution.sessionID)
      const baseModel = input.model === undefined ? parent.model : yield* resolveModelRef(models, input.model)
      // llm() defaults to lower reasoning effort unless the caller asked for a specific effort or #variant.
      const model = yield* applyEffort(
        models,
        baseModel,
        input.effort,
        input.effort === undefined && baseModel?.variant === undefined,
      )
      const request = {
        sessionID: execution.sessionID,
        history: false,
        ...(input.system === undefined ? {} : { system: input.system }),
        ...(model === undefined ? {} : { model }),
      }
      const output = input.output
      if (output === undefined) return (yield* sessions.generate({ ...request, prompt: input.prompt })).text
      // Each attempt tells the model what was wrong with the last answer.
      const attempt = (issues: string | undefined, remaining: number): Effect.Effect<unknown, unknown> =>
        Effect.gen(function* () {
          const result = yield* sessions.generate({
            ...request,
            output: output.json,
            prompt:
              issues === undefined
                ? input.prompt
                : `${input.prompt}\n\nYour previous answer did not match the required schema:\n${issues}\nAnswer again, fixing these.`,
          })
          const checked =
            result.output === undefined
              ? Result.fail("- the answer did not use the required output tool")
              : CodeModeAgents.check(output, result.output)
          if (Result.isSuccess(checked)) return checked.success
          if (remaining > 1) return yield* attempt(checked.failure, remaining - 1)
          return yield* fail(
            `llm() did not return a value that matches the schema after ${LLM_ATTEMPTS} attempts:\n${checked.failure}`,
          )
        })
      return yield* attempt(undefined, LLM_ATTEMPTS)
    })

    yield* registry.register({
      start: (input, execution) => start(input, execution).pipe(Effect.mapError(callError)),
      llm: (input, execution) => llm(input, execution).pipe(Effect.mapError(callError)),
    })

    yield* skills.transform((editor) => {
      editor.add(
        Skill.Info.make({
          id: Skill.ID.make("codemode-agents"),
          name: Skill.Name.make("Code Mode agents"),
          description: SkillDescription,
          path: AbsolutePath.make("skill://codemode-agents/SKILL.md"),
          content: skillContent,
        }),
      )
    })
  }),
}

// Maps a requested effort level onto the model's supported variants (exact match, else nearest lower variant).
// For `defaultLow`, prefers `low` (then `minimal`/`none`) so fast `llm()` calls don't burn heavy reasoning tokens.
const applyEffort = Effect.fn("CodeModeAgents.applyEffort")(function* (
  models: Model.Interface,
  ref: Model.Ref | undefined,
  effort: CodeModeAgents.Effort | undefined,
  defaultLow: boolean,
) {
  if (ref === undefined) return undefined
  if (effort === undefined && !defaultLow) return ref
  const info = yield* models.get(ref.providerID, ref.id)
  if (info === undefined || info.variants.length === 0) return ref
  const available = new Set<string>(info.variants.map((item) => item.id))
  const pick =
    effort !== undefined
      ? (CodeModeAgents.EFFORTS.slice(0, CodeModeAgents.EFFORTS.indexOf(effort) + 1)
          .toReversed()
          .find((candidate) => available.has(candidate)) ??
        CodeModeAgents.EFFORTS.slice(CodeModeAgents.EFFORTS.indexOf(effort) + 1).find((candidate) =>
          available.has(candidate),
        ))
      : (["low", "minimal", "none"] as const).find((candidate) => available.has(candidate))
  if (pick === undefined) return ref
  return Model.Ref.make({ providerID: ref.providerID, id: ref.id, variant: Model.VariantID.make(pick) })
})

const fail = (message: string) => Effect.fail(new CodeModeAgents.CallError({ message, limit: false }))

const isLimit = (type: string) => /rate-limit|quota|-limit$/.test(type)

const callError = (error: unknown) => {
  if (error instanceof CodeModeAgents.CallError) return error
  const session = toSessionError(error)
  return new CodeModeAgents.CallError({ message: session.message, limit: isLimit(session.type) })
}

const followUpStructured = (message: string) =>
  `${message}\n\nWhen you are done, call the \`${OUTPUT_TOOL}\` tool once with your result. Its input schema is the shape the script needs; your turn ends as soon as it is accepted. Do not put the result in a text reply.`

const frame = (prompt: string, structured: boolean) =>
  [
    "You are a subagent started by a Code Mode script. The script reads your response as data as soon as you stop; no person reads it.",
    "- Do the task below, and only that task.",
    "- If a background script or shell command is running and your answer depends on it, wait for it (`tools.wait(...)` when available) before finishing instead of ending your turn early. Anything still running when the worker closes is stopped.",
    structured
      ? `- When you are done, call the \`${OUTPUT_TOOL}\` tool once with your result. Its input schema is the shape the script needs; your turn ends as soon as it is accepted. Do not put the result in a text reply.`
      : "- End with the result itself as your final message: no greetings, confirmations or summary of what you did. If asked for JSON, reply with only the JSON, with no code fence.",
    "",
    "Task:",
    prompt,
  ].join("\n")
