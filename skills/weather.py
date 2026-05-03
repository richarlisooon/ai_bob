
class WeatherSkill:
    def __init__(self, weather_service, nlp_engine, dialog_manager):
        self.weather = weather_service
        self.nlp = nlp_engine
        self.dialog = dialog_manager

    def handle(self, text: str, user_id: int) -> str:
        city_raw = self.nlp.extract_city(text)

        if city_raw:
            city = self.nlp.normalize_city(city_raw)
            is_forecast = self._is_forecast_request(text)
            if is_forecast:
                return self.weather.get_forecast(city)
            return self.weather.get_current(city)
        else:
            # Город не найден — запрашиваем через FSM
            from dialog_manager import DialogState
            is_forecast = self._is_forecast_request(text)
            self.dialog.set_context(user_id, 'is_forecast', is_forecast)
            self.dialog.set_state(user_id, DialogState.WAIT_CITY)
            return "в каком городе?"

    def _is_forecast_request(self, text: str) -> bool:
        forecast_words = ['завтра', 'на завтра', 'завтрашн', 'следующий день', 'прогноз']
        return any(w in text.lower() for w in forecast_words)
