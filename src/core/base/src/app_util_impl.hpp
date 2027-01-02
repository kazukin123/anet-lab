#pragma once

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "anet/app_util.hpp"

namespace anet::internal {

    // ======================================================
    // 実行ファイルとデータの場所
    // ======================================================

    std::filesystem::path ResolveAppDataDir(
        const std::filesystem::path& data_root,
        const std::optional<std::filesystem::path>& user_config_root);


    // ======================================================
    // AppSound
    // ======================================================

    /// 音源定義を検証し、16 bit モノラル PCM の WAV データにする。
    std::vector<std::uint8_t> MakeSoundWav(std::span<const SoundTone> tones, double volume);

    /// 再生できる 1 つの音源。SoundPlayer の再生スレッドだけが Start と Stop を呼ぶ。
    class SoundClip {
    public:
        virtual ~SoundClip() = default;

        /// 先頭から非同期に鳴らし始める。鳴らせなければ false を返す。
        virtual bool Start() const noexcept = 0;
        /// 再生を止める。戻ったあとは、音源のメモリを解放してよい。
        virtual void Stop() const noexcept = 0;
    };

    /// 再生の要求を 1 本の再生スレッドで順に処理する。再生中の音源は、止めるまで共有所有して保持する。
    class SoundPlayer final {
    public:
        SoundPlayer() = default;
        ~SoundPlayer();

        SoundPlayer(const SoundPlayer&) = delete;
        SoundPlayer& operator=(const SoundPlayer&) = delete;

        /// 再生を要求して、すぐに戻る。まだ始まっていない前の要求は、この要求で置き換える。
        void Play(std::shared_ptr<const SoundClip> clip);
        /// clip の待っている要求を取り消し、再生中なら止めるよう要求する。ほかの音には触れない。
        void Cancel(const SoundClip& clip);
    private:
        void RunLoop();
    private:
        std::mutex mutex_;
        std::condition_variable wakeup_;
        std::shared_ptr<const SoundClip> pending_;
        std::shared_ptr<const SoundClip> playing_;
        bool stop_playing_ = false;
        bool closing_ = false;
        std::thread worker_;
    };

} // namespace anet::internal
