
const chatBox = document.getElementById("chatBox");
const userInput = document.getElementById("userInput");
const chatForm = document.getElementById("chatForm");
const sendButton = document.getElementById("sendButton");

let busy = false;

function addMessage(message, type) {
    const div = document.createElement("div");

    div.className = `message ${type}`;
    div.textContent = message;

    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;

    return div;
}

async function sendMessage() {
    const question = userInput.value.trim();

    if (!question || busy) return;

    busy = true;
    sendButton.disabled = true;

    addMessage(question, "user");
    userInput.value = "";

    const loading = addMessage(
        "AI is thinking...",
        "bot"
    );

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "Unable to process request."
            );
        }

        loading.remove();

        let answer = data.response || "No response received.";

        if (data.ticket) {
            answer += "\n\nCategory: " + data.ticket.category;
            answer += "\nPriority: " + data.ticket.priority;
            answer += "\nDepartment: " + data.ticket.department;
        }

        if (data.status === "pending_review") {
            answer += "\n\nYour request requires human review.";
            answer += "\nReference ID: " + data.thread_id;
        }

        addMessage(answer, "bot");

    } catch (error) {
        loading.remove();

        addMessage(
            "Error: " + error.message,
            "bot"
        );

    } finally {
        busy = false;
        sendButton.disabled = false;
        userInput.focus();
    }
}

function quickMessage(message) {
    if (busy) return;

    userInput.value = message;
    sendMessage();
}

chatForm.addEventListener("submit", function(event) {
    event.preventDefault();
    sendMessage();
});
