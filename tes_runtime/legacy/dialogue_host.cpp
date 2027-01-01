#include "dialogue_host.h"

#include <cstdio>
#include <mutex>
#include <utility>

#include "log.h"
#include "menu.h"

namespace tesruntime {

namespace {

std::mutex g_mutex;
DialogueShow g_show = nullptr;
DialogueClosed g_closed = nullptr;
bool g_changed = false;
std::vector<DialogueCommand> g_commands;

}  // namespace

bool DialogueHosted() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    return g_show != nullptr;
}

void MarkDialogueChanged() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    g_changed = true;
}

bool TakeDialogueChanged() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    return g_show && std::exchange(g_changed, false);
}

// Called without the lock, as the plugin may call back.
void ShowDialogue(const std::string& json) {
    DialogueShow show;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        show = g_show;
    }
    if (show) show(json.data(), static_cast<std::uint32_t>(json.size()));
}

void DialogueHostClosed() {
    DialogueClosed closed;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        closed = g_closed;
        g_commands.clear();
    }
    if (closed) closed();
}

std::vector<DialogueCommand> TakeDialogueCommands() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    return std::exchange(g_commands, {});
}

std::string JsonText(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '\r') continue;
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char code[8];
            std::snprintf(code, sizeof(code), "\\u%04x", static_cast<unsigned>(c));
            out += code;
        } else {
            out += c;
        }
    }
    return out + '"';
}

}  // namespace tesruntime

extern "C" {

bool LegacyRuntime_SetDialogueHost(std::uint32_t version, tesruntime::DialogueShow show,
                                   tesruntime::DialogueClosed closed, bool pauses) {
    using namespace tesruntime;
    if (version != kDialogueHostVersion) {
        Log("conversation: a plugin wants to show it with interface %u, this one is %u", version,
            kDialogueHostVersion);
        return false;
    }
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        g_show = show;
        g_closed = show ? closed : nullptr;
        g_changed = true;
    }
    mw::DialogueMenu().SetHidden(show != nullptr, pauses || !show);
    Log("conversation: shown by %s, the game %s", show ? "another plugin" : "its own movie",
        pauses || !show ? "pauses" : "goes on");
    return true;
}

void LegacyRuntime_SetDialogueFreeMove(bool free) {
    tesruntime::mw::DialogueMenu().SetKeepsControls(free);
    tesruntime::Log("conversation: the player %s meanwhile", free ? "can walk" : "stands still");
}

void LegacyRuntime_DialogueCommand(std::int32_t kind, const char* text, std::int32_t number) {
    using namespace tesruntime;
    const std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_show) return;
    g_commands.push_back({static_cast<DialogueCommandKind>(kind), text ? text : "", number});
}

}  // extern "C"
