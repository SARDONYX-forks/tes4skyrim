// Lets another SKSE plugin show the Morrowind conversation in place of the
// movie. The menu stays on the engine's stack, so pausing, input contexts and
// the services that follow it work as before; only its movie is not drawn and
// it asks for no cursor. Without such a plugin nothing changes.
//
// The plugin gets the whole conversation as JSON after every change, and sends
// back what the player chose. Both exports may be called from any thread;
// `show` and `closed` are called on the game's thread.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tesruntime {

constexpr std::uint32_t kDialogueHostVersion = 1;

// `json` is UTF-8 and only valid during the call.
using DialogueShow = void (*)(const char* json, std::uint32_t length);
using DialogueClosed = void (*)();

// The numbers of the kinds are part of the interface.
enum class DialogueCommandKind : std::int32_t {
    Ask = 0,      // `text`: the topic
    Service = 1,  // `text`: the id of the service
    Choose = 2,   // `number`: the index of the choice
    Pick = 3,     // `number`: the row of the list that a service opened
    Leave = 4,    // closes that list if there is one, else the conversation
};

struct DialogueCommand {
    DialogueCommandKind kind;
    std::string text;
    std::int32_t number;
};

// Whether a plugin shows the conversation now.
bool DialogueHosted();
// The conversation differs from what the plugin was last told.
void MarkDialogueChanged();
// Whether it does, once per change and only while there is a plugin.
bool TakeDialogueChanged();
void ShowDialogue(const std::string& json);
void DialogueHostClosed();
std::vector<DialogueCommand> TakeDialogueCommands();

// `text` as a JSON string, with its quotes and without carriage returns.
std::string JsonText(const std::string& text);

}  // namespace tesruntime

extern "C" {
// Attaches the plugin, or detaches it when `show` is null. `pauses`: whether the
// game stands still, from the next conversation on. False when this runtime
// speaks another version.
__declspec(dllexport) bool LegacyRuntime_SetDialogueHost(std::uint32_t version, tesruntime::DialogueShow show,
                                                         tesruntime::DialogueClosed closed, bool pauses);
// Whether the player can walk and look around meanwhile, from the next
// conversation on. Then the game never pauses. The plugin has to keep the input
// of its own from the game. Without this call, the player stands still.
__declspec(dllexport) void LegacyRuntime_SetDialogueFreeMove(bool free);
// `text` may be null.
__declspec(dllexport) void LegacyRuntime_DialogueCommand(std::int32_t kind, const char* text, std::int32_t number);
}
