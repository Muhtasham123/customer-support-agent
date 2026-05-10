from fastapi import FastAPI, Request
from fastapi.responses import Response
from twilio.twiml.messaging_response import MessagingResponse
from rag_pipeline import get_qa_chain
import traceback
import asyncio
import re
app = FastAPI()

print("Loading QA Chain...")
qa_chain = get_qa_chain()
print("QA Chain Loaded")


@app.post("/whatsapp")
async def whatsapp_bot(request: Request):
    try:
        print("Incoming request")

        form = await request.form()
        msg = form.get("Body")

        print("User message:", msg)

        response = await asyncio.to_thread(qa_chain.invoke, msg)

        response = re.sub('<.*?>','', response)

        print("Bot response:", response)

        twilio_response = MessagingResponse()
        twilio_response.message(str(response))

        return Response(
            content = str(twilio_response),
            media_type="application/xml"
        )

    except Exception as e:
        print("ERROR:")
        traceback.print_exc()

        twilio_response = MessagingResponse()
        twilio_response.message("Server crashed internally")

        return Response(
            content = str(twilio_response),
            media_type="application/xml"
        )