import cv2
import numpy as np
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import mediapipe as mp
import time
import random
from tensorflow.keras.models import load_model
from functools import partial
import sys

# --- Kivy Imports ---
from kivy.app import App
from kivy.lang import Builder
from kivy.uix.screenmanager import ScreenManager, Screen, NoTransition
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.core.window import Window
from kivy.properties import ObjectProperty
from kivy.factory import Factory
from kivy.utils import get_color_from_hex

# Set window size
Window.size = (1280, 720)

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=1, circle_radius=1),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=1, circle_radius=1))
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=2, circle_radius=2))

def extract_keypoints(results):
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    if results.pose_landmarks:
        pose_landmarks = results.pose_landmarks.landmark
        left_shoulder = pose_landmarks[mp_holistic.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = pose_landmarks[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value]
        center_point_x = (left_shoulder.x + right_shoulder.x) / 2
        center_point_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_dist = np.linalg.norm([left_shoulder.x - right_shoulder.x, left_shoulder.y - right_shoulder.y])
        if shoulder_dist < 1e-6: shoulder_dist = 1
        if results.left_hand_landmarks:
            lh_landmarks = results.left_hand_landmarks.landmark
            lh = np.array([[
                (lm.x - center_point_x) / shoulder_dist,
                (lm.y - center_point_y) / shoulder_dist,
                lm.z / shoulder_dist
            ] for lm in lh_landmarks]).flatten()
        if results.right_hand_landmarks:
            rh_landmarks = results.right_hand_landmarks.landmark
            rh = np.array([[
                (lm.x - center_point_x) / shoulder_dist,
                (lm.y - center_point_y) / shoulder_dist,
                lm.z / shoulder_dist
            ] for lm in rh_landmarks]).flatten()
    return np.concatenate([lh, rh])

# --- Load Model ---
try:
    model_path = resource_path('action.h5')
    model = load_model(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Configuration & Data ---
SIGN_DATA = {
    'a': {'type': 'image', 'path': resource_path('assets/images/hints/A.jpg')},
    'b': {'type': 'image', 'path': resource_path('assets/images/hints/B.jpg')},
    'c': {'type': 'image', 'path': resource_path('assets/images/hints/C.jpg')},
    'd': {'type': 'image', 'path': resource_path('assets/images/hints/D.jpg')},
    'e': {'type': 'image', 'path': resource_path('assets/images/hints/E.jpg')},
    'f': {'type': 'image', 'path': resource_path('assets/images/hints/F.jpg')},
    'g': {'type': 'image', 'path': resource_path('assets/images/hints/G.jpg')},
    'h': {'type': 'image', 'path': resource_path('assets/images/hints/H.jpg')},
    'i': {'type': 'image', 'path': resource_path('assets/images/hints/I.jpg')},
    'j': {'type': 'image', 'path': resource_path('assets/images/hints/J.jpg')},
    'k': {'type': 'image', 'path': resource_path('assets/images/hints/K.jpg')},
    'l': {'type': 'image', 'path': resource_path('assets/images/hints/L.jpg')},
    'm': {'type': 'image', 'path': resource_path('assets/images/hints/M.jpg')},
    'n': {'type': 'image', 'path': resource_path('assets/images/hints/N.jpg')},
    'o': {'type': 'image', 'path': resource_path('assets/images/hints/O.jpg')},
    'p': {'type': 'image', 'path': resource_path('assets/images/hints/P.jpg')},
    'q': {'type': 'image', 'path': resource_path('assets/images/hints/Q.jpg')},
    'r': {'type': 'image', 'path': resource_path('assets/images/hints/R.jpg')},
    's': {'type': 'image', 'path': resource_path('assets/images/hints/S.jpg')},
    't': {'type': 'image', 'path': resource_path('assets/images/hints/T.jpg')},
    'u': {'type': 'image', 'path': resource_path('assets/images/hints/U.jpg')},
    'v': {'type': 'image', 'path': resource_path('assets/images/hints/V.jpg')},
    'w': {'type': 'image', 'path': resource_path('assets/images/hints/W.jpg')},
    'x': {'type': 'image', 'path': resource_path('assets/images/hints/X.jpg')},
    'y': {'type': 'image', 'path': resource_path('assets/images/hints/Y.jpg')},
    'z': {'type': 'image', 'path': resource_path('assets/images/hints/Z.jpg')},
}

ALL_ACTIONS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'nothing', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']

class StyledButton(Button):
    pass

# --- Base Game Screen Class ---
class GameScreen(Screen):
    kivy_image = ObjectProperty(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.capture = None
        self.holistic_model = None
        self.sequence = []
        self.current_prediction = ""
        self.prediction_history = []
        self.threshold = 0.8
        self.hands_detected = False

    def on_enter(self, *args):
        if not self.capture: self.capture = cv2.VideoCapture(0)
        if not self.holistic_model: self.holistic_model = mp_holistic.Holistic(min_detection_confidence=0.5,
                                                                               min_tracking_confidence=0.5)
        Clock.schedule_interval(self.update, 1.0 / 30.0)

    def on_leave(self, *args):
        Clock.unschedule(self.update)
        if self.capture:
            self.capture.release()
            self.capture = None
        if self.holistic_model:
            self.holistic_model.close()
            self.holistic_model = None

    def update(self, _):
        if not self.capture or not self.capture.isOpened(): return
        ret, frame = self.capture.read()
        if not ret: return

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray_frame)
        is_low_light = brightness < 70

        if hasattr(self, 'low_light_warning_label') and self.low_light_warning_label:
            if is_low_light:
                self.low_light_warning_label.text = "Peringatan: Kondisi cahaya redup"
            else:
                self.low_light_warning_label.text = ""

        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, self.holistic_model)
        draw_styled_landmarks(image, results)

        self.hands_detected = bool(results.left_hand_landmarks or results.right_hand_landmarks)
        keypoints = extract_keypoints(results)

        self.sequence.append(keypoints)
        self.sequence = self.sequence[-30:]

        if len(self.sequence) == 30 and model is not None:
            res = model.predict(np.expand_dims(self.sequence, axis=0), verbose=0)[0]
            prediction_index = np.argmax(res)

            if res[prediction_index] > self.threshold:
                self.prediction_history.append(prediction_index)
                self.prediction_history = self.prediction_history[-10:]
                if len(self.prediction_history) > 5 and all(
                        p == prediction_index for p in self.prediction_history[-5:]):
                    self.current_prediction = ALL_ACTIONS[prediction_index]

        self.handle_prediction()

        buf = cv2.flip(image, 0).tobytes()
        texture = Texture.create(size=(image.shape[1], image.shape[0]), colorfmt='bgr')
        texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
        if self.kivy_image: self.kivy_image.texture = texture

    def handle_prediction(self):
        pass

# --- Basic Screens ---
class MenuScreen(Screen): pass
class HowToPlayScreen(Screen): pass
class PlayScreen(Screen): pass
class CategoryScreen(Screen): pass

class DictionaryScreen(Screen):
    dictionary_grid = ObjectProperty(None)

    def on_enter(self, *args):
        self.dictionary_grid.clear_widgets()
        for letter in sorted(SIGN_DATA.keys()):
            btn = Factory.AlphabetButton(text=letter.upper())
            btn.bind(on_release=partial(self.select_letter, letter))
            self.dictionary_grid.add_widget(btn)

    def select_letter(self, letter, instance):
        self.manager.get_screen('learn').set_letter(letter)
        self.manager.current = 'learn'

# --- Learning Mode ---
class LearnScreen(GameScreen):
    target_label = ObjectProperty(None)
    feedback_label = ObjectProperty(None)
    hint_box = ObjectProperty(None)
    low_light_warning_label = ObjectProperty(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.all_letters = sorted(list(SIGN_DATA.keys()))
        self.current_letter_index = 0
        self.is_waiting_for_next = False
        self.default_text_color = get_color_from_hex('#DEE1E3')
        self.correct_text_color = get_color_from_hex('#50E3C2')

    def set_letter(self, letter):
        self.current_letter_index = self.all_letters.index(letter)
        self.update_display()

    def update_display(self):
        self.is_waiting_for_next = False
        self.current_prediction = ""
        target_sign = self.all_letters[self.current_letter_index]
        self.target_label.text = f"Latih: {target_sign.upper()}"
        sign_info = SIGN_DATA[target_sign]
        self.hint_box.clear_widgets()
        if os.path.exists(sign_info['path']):
            self.hint_box.add_widget(Image(source=sign_info['path'], allow_stretch=True))
        else:
            self.hint_box.add_widget(Label(text="", halign='center'))
        if self.feedback_label:
            self.feedback_label.color = self.default_text_color

    def go_prev(self):
        if self.current_letter_index > 0:
            self.current_letter_index -= 1
            self.update_display()

    def go_next(self):
        if self.current_letter_index < len(self.all_letters) - 1:
            self.current_letter_index += 1
            self.update_display()

    def auto_go_next(self, dt):
        self.go_next()

    def handle_prediction(self):
        if self.is_waiting_for_next:
            return
        target_sign = self.all_letters[self.current_letter_index]
        if self.current_prediction == target_sign:
            self.is_waiting_for_next = True
            self.feedback_label.text = "Benar!"
            self.feedback_label.color = self.correct_text_color
            Clock.schedule_once(self.auto_go_next, 1.5)
            return
        if self.current_prediction and self.current_prediction != 'nothing':
            self.feedback_label.text = f"Terdeteksi: {self.current_prediction.upper()}"
            self.feedback_label.color = self.default_text_color
        else:
            if self.hands_detected:
                self.feedback_label.text = ""
            else:
                self.feedback_label.text = 'Arahkan tangan ke kamera...'
            self.feedback_label.color = self.default_text_color

# --- Spelling Quiz Mode ---
class QuizScreen(GameScreen):
    word_box = ObjectProperty(None)
    feedback_label = ObjectProperty(None)
    hint_image = ObjectProperty(None)
    low_light_warning_label = ObjectProperty(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.word_lists = {
            'Hewan': ["AYAM", "BEBEK", "CICAK", "DOMBA", "ELANG", "FLAMINGO", "GAJAH", "HARIMAU", "IKAN", "JERAPAH",
                      "KUCING", "LANDAK", "MONYET", "NYAMUK", "ORANGUTAN", "PANDA", "RUSA", "SAPI", "TIKUS", "ULAR",
                      "WALRUS", "YAK", "ZEBRA"],
            'Buah': ["APEL", "BELIMBING", "CERI", "DURIAN", "FRAMBOS", "GANDARIA", "JAMBU", "KELAPA", "LECI", "MANGGA",
                     "NANAS", "PISANG", "RAMBUTAN", "SALAK", "TOMAT", "VANILI", "ZAITUN"],
            'Pekerjaan': ["ARSITEK", "BURUH", "DOKTER", "FOTOGRAFER", "GURU", "INSINYUR", "JURNALIS", "KASIR", "MONTIR",
                          "NELAYAN", "OJEK", "PILOT", "REPORTER", "SATPAM", "TUKANG", "WARTAWAN"]
        }
        self.quiz_words = []
        self.session_words = []
        self.current_word = ""
        self.current_letter_index = 0
        self.letter_labels = []
        self.default_text_color = get_color_from_hex('#DEE1E3')
        self.correct_text_color = get_color_from_hex('#50E3C2')
        self.category_complete = False
        self.current_category = ""

    def on_enter(self, *args):
        super().on_enter(*args)
        if not self.category_complete:
            if self.quiz_words:
                self.start_new_word()

    def on_leave(self, *args):
        super().on_leave(*args)
        if self.word_box: self.word_box.clear_widgets()
        if self.hint_image: self.hint_image.source = ''
        if self.feedback_label: self.feedback_label.text = ''
        if self.low_light_warning_label: self.low_light_warning_label.text = ''
        self.current_word = ""
        self.current_letter_index = 0
        self.letter_labels = []

    def set_category(self, category_name):
        if category_name in self.word_lists:
            self.quiz_words = self.word_lists[category_name]
            self.session_words = self.quiz_words.copy()
            random.shuffle(self.session_words)
            self.category_complete = False
            self.current_category = category_name

    def start_new_word(self):
        if not self.session_words:
            self.category_complete = True
            self.feedback_label.text = "Selamat! Kamu telah menyelesaikan kategori ini."
            self.feedback_label.color = self.correct_text_color
            self.word_box.clear_widgets()
            if self.hint_image: self.hint_image.source = ''
            self.current_word = ""
            return

        self.current_word = self.session_words.pop()
        self.current_letter_index = 0
        self.feedback_label.text = ''
        self.feedback_label.color = self.default_text_color

        if self.hint_image and self.current_category:
            image_filename = self.current_word.capitalize()
            image_path = resource_path(f"assets/images/kuis/{self.current_category}/{image_filename}.png")
            if os.path.exists(image_path):
                self.hint_image.source = image_path
            else:
                self.hint_image.source = ''

        self.word_box.clear_widgets()
        self.letter_labels = []
        font_path = App.get_running_app().resource_path('assets/fonts/poppins.bold.ttf')
        for letter in self.current_word:
            lbl = Label(text=letter, font_name=font_path, font_size='40sp', color=(1, 1, 1, 0.5), size_hint_x=None)
            self.letter_labels.append(lbl)
            self.word_box.add_widget(lbl)

    def handle_prediction(self):
        if self.category_complete or self.current_letter_index >= len(self.current_word):
            return
        target_letter = self.current_word[self.current_letter_index].lower()
        if self.current_prediction == target_letter:
            self.letter_labels[self.current_letter_index].color = (80 / 255, 227 / 255, 194 / 255, 1)
            self.current_letter_index += 1
            if self.current_letter_index == len(self.current_word):
                self.feedback_label.text = "Kerja Bagus!"
                self.feedback_label.color = self.correct_text_color
                Clock.schedule_once(lambda dt: self.start_new_word(), 2)


class MultipleChoiceQuizScreen(GameScreen):
    question_label = ObjectProperty(None)
    option_a_label = ObjectProperty(None)
    option_b_label = ObjectProperty(None)
    option_c_label = ObjectProperty(None)
    option_d_label = ObjectProperty(None)
    feedback_label = ObjectProperty(None)
    score_label = ObjectProperty(None)
    low_light_warning_label = ObjectProperty(None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.questions = [
            {"q": "Apa kepanjangan dari BISINDO?", "a": "Bahasa Isyarat Indonesia", "b": "Bahasa Ibu Indonesia",
             "c": "Bahasa Internasional", "d": "Bahasa Isyarat Daerah", "ans": "a"},
            {"q": "Organisasi dunia yang menaungi Tuli adalah?", "a": "WHO", "b": "WFD", "c": "UNICEF", "d": "UNESCO",
             "ans": "b"},
            {"q": "Hari Bahasa Isyarat Internasional diperingati setiap?", "a": "17 Agustus", "b": "23 September",
             "c": "3 Desember", "d": "1 Mei", "ans": "b"},
            {"q": "Apa syarat utama komunikasi dengan teman Tuli?", "a": "Berteriak", "b": "Kontak Mata",
             "c": "Menutup Mulut", "d": "Memalingkan Wajah", "ans": "b"},
            {"q": "Sistem isyarat yang dibuat pemerintah disebut?", "a": "BISINDO", "b": "ASL", "c": "SIBI", "d": "JSL",
             "ans": "c"},
            {"q": "Bahasa Isyarat bersifat?", "a": "Universal", "b": "Berbeda tiap negara", "c": "Sama di Asia",
             "d": "Hanya ada satu", "ans": "b"},
            {"q": "Cara memanggil teman Tuli yang jauh?", "a": "Melambaikan tangan", "b": "Bertepuk tangan",
             "c": "Berteriak", "d": "Melempar barang", "ans": "a"},
            {"q": "Cara memanggil teman Tuli di sebelah?", "a": "Menginjak kaki", "b": "Menepuk bahu pelan",
             "c": "Meniup telinga", "d": "Mencubit", "ans": "b"},
            {"q": "Budaya Tuli sangat mengutamakan aspek?", "a": "Pendengaran", "b": "Visual", "c": "Suara",
             "d": "Tulisan", "ans": "b"},
            {"q": "Juru Bahasa Isyarat bertugas untuk?", "a": "Mengajar", "b": "Menerjemahkan", "c": "Menghibur",
             "d": "Menilai", "ans": "b"},
            {"q": "Singkatan ABD dalam dunia Tuli adalah?", "a": "Alat Bantu Dengar", "b": "Alat Belajar Dasar",
             "c": "Asosiasi Bahasa Dunia", "d": "Aku Bisa Dengar", "ans": "a"},
            {"q": "Isyarat abjad 'A' bentuk tangannya?", "a": "Kepalan tangan", "b": "Telunjuk naik", "c": "Jari V",
             "d": "Tangan terbuka", "ans": "a"},
            {"q": "Isyarat abjad 'L' menggunakan jari?", "a": "Kelingking", "b": "Jempol & Telunjuk",
             "c": "Tengah & Manis", "d": "Semua jari", "ans": "b"},
            {"q": "Organisasi Tuli di Indonesia disingkat?", "a": "GERKATIN", "b": "PERTUNI", "c": "HWDI", "d": "IKWI",
             "ans": "a"},
            {"q": "Apakah semua Tuli bisa baca gerak bibir?", "a": "Ya, semua bisa", "b": "Tidak semua",
             "c": "Hanya wanita", "d": "Hanya pria", "ans": "b"},
            {"q": "Bahasa Isyarat Internasional disebut?", "a": "IS (International Sign)", "b": "World Sign",
             "c": "Global Hand", "d": "Universal Sign", "ans": "a"},
            {"q": "Ekspresi wajah dalam isyarat disebut?", "a": "Muka Dua", "b": "Non-manual", "c": "Pantomim",
             "d": "Mimikri", "ans": "b"},
            {"q": "Huruf 'V' menggunakan berapa jari?", "a": "Satu", "b": "Dua", "c": "Tiga", "d": "Empat", "ans": "b"},
            {"q": "Huruf 'C' bentuknya seperti?", "a": "Lingkaran", "b": "Huruf C", "c": "Garis lurus", "d": "Kotak",
             "ans": "b"},
            {"q": "Komunitas Tuli lebih nyaman disebut?", "a": "Tunarungu", "b": "Tuli", "c": "Cacat", "d": "Bisu",
             "ans": "b"},
        ]
        self.current_question_index = 0
        self.score = 0
        self.waiting_for_next = False
        self.game_over = False

    def on_enter(self, *args):
        super().on_enter(*args)
        self.reset_game()

    def reset_game(self):
        self.score = 0
        self.current_question_index = 0
        self.game_over = False
        self.waiting_for_next = False
        self.update_score_label()
        self.load_question()

    def update_score_label(self):
        if self.score_label:
            self.score_label.text = f"Skor: {self.score}/{len(self.questions)}"

    def load_question(self):
        if self.current_question_index >= len(self.questions):
            self.game_over = True
            self.show_final_score()
            return

        q_data = self.questions[self.current_question_index]
        self.question_label.text = q_data['q']
        self.option_a_label.text = f"A. {q_data['a']}"
        self.option_b_label.text = f"B. {q_data['b']}"
        self.option_c_label.text = f"C. {q_data['c']}"
        self.option_d_label.text = f"D. {q_data['d']}"
        self.feedback_label.text = "Jawab dengan isyarat A, B, C, atau D"
        self.feedback_label.color = (1, 1, 1, 1)
        self.waiting_for_next = False

        # --- FIX: Clear AI Memory to prevent instant answering ---
        self.sequence = []
        self.prediction_history = []
        self.current_prediction = ""
        # -----------------------------------------------------------------

        # Reset colors
        default_color = (1, 1, 1, 1)
        self.option_a_label.color = default_color
        self.option_b_label.color = default_color
        self.option_c_label.color = default_color
        self.option_d_label.color = default_color

    def handle_prediction(self):
        if self.waiting_for_next or self.game_over:
            return

        prediction = self.current_prediction.lower()

        # Only accept A, B, C, D
        if prediction not in ['a', 'b', 'c', 'd']:
            return

        self.waiting_for_next = True
        correct_answer = self.questions[self.current_question_index]['ans']

        # Highlight logic
        selected_label = getattr(self, f"option_{prediction}_label")

        if prediction == correct_answer:
            self.score += 1
            self.feedback_label.text = "BENAR!"
            self.feedback_label.color = (0, 1, 0, 1)
            selected_label.color = (0, 1, 0, 1)  # Green
        else:
            self.feedback_label.text = "SALAH!"
            self.feedback_label.color = (1, 0, 0, 1)
            selected_label.color = (1, 0, 0, 1)  # Red
            # Show correct one too
            correct_label = getattr(self, f"option_{correct_answer}_label")
            correct_label.color = (0, 1, 0, 1)

        self.update_score_label()
        Clock.schedule_once(self.next_question_callback, 2.5)

    def next_question_callback(self, dt):
        self.current_question_index += 1
        self.load_question()

    def show_final_score(self):
        self.question_label.text = "Kuis Selesai!"
        self.option_a_label.text = ""
        self.option_b_label.text = ""
        self.option_c_label.text = ""
        self.option_d_label.text = ""
        self.feedback_label.text = f"Skor Akhir: {self.score} dari {len(self.questions)}"
        self.feedback_label.color = (1, 1, 0, 1)


# --- Main App Class ---
class IsyaratKuApp(App):
    def resource_path(self, relative_path):
        return resource_path(relative_path)

    def build(self):
        # Using the global resource_path here is fine
        Builder.load_file(resource_path('isyaratku.kv'))

        sm = ScreenManager(transition=NoTransition())
        sm.add_widget(MenuScreen(name='menu'))
        sm.add_widget(HowToPlayScreen(name='how_to_play'))
        sm.add_widget(PlayScreen(name='play'))
        sm.add_widget(DictionaryScreen(name='dictionary'))
        sm.add_widget(LearnScreen(name='learn'))
        sm.add_widget(CategoryScreen(name='category'))
        sm.add_widget(QuizScreen(name='quiz'))
        # Register new screen
        sm.add_widget(MultipleChoiceQuizScreen(name='multiple_choice'))
        return sm

    def load_kv(self, filename=None):
        pass

if __name__ == '__main__':
    IsyaratKuApp().run()