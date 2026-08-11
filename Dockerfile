FROM python:3.14

ADD main.py .
ADD models .

RUN apt-get update
RUN apt-get install libasound-dev libportaudio2 libportaudiocpp0 portaudio19-dev -y

RUN pip install numpy requests pyaudio openwakeword python-dotenv

CMD ["python", "./main.py"]